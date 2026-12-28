# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Every streamed output item has its own output_index, and the finished response lists the items in that order."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from ogx_api import CreateResponseRequest
from ogx_api.inference import OpenAIChatCompletionChunkWithReasoning
from ogx_api.openai_responses import (
    OpenAIResponseInputTool,
    OpenAIResponseInputToolFunction,
    OpenAIResponseInputToolMCP,
    OpenAIResponseInputToolWebSearch,
    OpenAIResponseReasoning,
)

_INTERIM = "Let me look that up."
_SUMMARY = "In short."


def _chunk(delta: dict[str, Any], finish_reason: str | None = None) -> ChatCompletionChunk:
    choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    return ChatCompletionChunk.model_validate(
        {"id": "c", "created": 1, "model": "m", "object": "chat.completion.chunk", "choices": [choice]}
    )


def _thinking(*pieces: str) -> list[Any]:
    return [OpenAIChatCompletionChunkWithReasoning(chunk=_chunk({}), reasoning_content=piece) for piece in pieces]


def _text(*pieces: str) -> list[Any]:
    return [_chunk({"content": piece}) for piece in pieces]


def _call(index: int, name: str, call_id: str | None = None) -> list[Any]:
    """A tool call as models stream it: its name first, then its arguments in pieces."""
    first = {"index": index, "id": call_id or f"call_{index}", "type": "function"}
    return [
        _chunk({"tool_calls": [{**first, "function": {"name": name, "arguments": ""}}]}),
        *[_chunk({"tool_calls": [{"index": index, "function": {"arguments": a}}]}) for a in ('{"query":', '"q"}')],
    ]


_CALLS = [_chunk({}, "tool_calls")]
_ANSWER = [*_text("Hel", "lo"), _chunk({}, "stop")]
_THINKING = _thinking("First ", "this.")


def _functions(*names: str) -> list[OpenAIResponseInputTool]:
    return [
        OpenAIResponseInputToolFunction(type="function", name=name, parameters={"type": "object"}, strict=None)
        for name in names
    ]


def _calc(require_approval: str = "never") -> OpenAIResponseInputToolMCP:
    return OpenAIResponseInputToolMCP(
        server_label="calc", server_url="http://calc.example.com/mcp/calc", require_approval=require_approval
    )


_WEB = OpenAIResponseInputToolWebSearch(type="web_search")


@dataclass
class Case:
    turns: list[list[Any]]
    announced: list[str]
    tools: list[OpenAIResponseInputTool] = field(default_factory=list)
    effort: bool = False


CASES = {
    "answer": Case([_ANSWER], ["message"]),
    "thinking_answer": Case([_THINKING + _ANSWER], ["reasoning", "message"], effort=True),
    "thinking_function_call": Case(
        [_THINKING + _call(0, "lookup") + _CALLS], ["reasoning", "function_call"], _functions("lookup"), effort=True
    ),
    "thinking_mcp_call_thinking_answer": Case(
        [_THINKING + _call(0, "run_calculator") + _CALLS, _THINKING + _ANSWER],
        ["mcp_list_tools", "reasoning", "mcp_call", "reasoning", "message"],
        [_calc()],
        effort=True,
    ),
    "thinking_web_search_thinking_answer": Case(
        [_THINKING + _call(0, "web_search") + _CALLS, _THINKING + _ANSWER],
        ["reasoning", "web_search_call", "reasoning", "message"],
        [_WEB],
        effort=True,
    ),
    "thinking_approval_request": Case(
        [_THINKING + _call(0, "run_calculator") + _CALLS],
        ["mcp_list_tools", "reasoning", "mcp_approval_request"],
        [_calc("always")],
        effort=True,
    ),
    "thinking_again_after_text": Case(
        [_THINKING + _text("Hello") + _thinking("Then that.") + _text(" again") + [_chunk({}, "stop")]],
        ["reasoning", "message", "reasoning"],
        effort=True,
    ),
    "two_function_calls": Case(
        [_call(0, "lookup") + _call(1, "other") + _CALLS],
        ["function_call", "function_call"],
        _functions("lookup", "other"),
    ),
    "function_call_then_mcp_call": Case(
        [_call(0, "lookup") + _call(1, "run_calculator") + _CALLS],
        ["mcp_list_tools", "function_call", "mcp_call"],
        [*_functions("lookup"), _calc()],
    ),
    "mcp_call_then_function_call": Case(
        [_call(0, "run_calculator") + _call(1, "lookup") + _CALLS],
        ["mcp_list_tools", "function_call", "mcp_call"],
        [*_functions("lookup"), _calc()],
    ),
    "unknown_tool_then_answer": Case([_call(0, "made_up") + _CALLS, _ANSWER], ["mcp_list_tools", "message"], [_calc()]),
}

# Text the model writes before a tool call: streamed, but not listed. The first message announced is that text.
INTERIM_CASES = {
    "text_function_call": Case(
        [_text(_INTERIM) + _call(0, "lookup") + _CALLS], ["message", "function_call"], _functions("lookup")
    ),
    "text_mcp_call_answer": Case(
        [_text(_INTERIM) + _call(0, "run_calculator") + _CALLS, _ANSWER],
        ["mcp_list_tools", "message", "mcp_call", "message"],
        [_calc()],
    ),
    "text_web_search_answer": Case(
        [_text(_INTERIM) + _call(0, "web_search") + _CALLS, _ANSWER], ["message", "web_search_call", "message"], [_WEB]
    ),
    "thinking_text_two_function_calls": Case(
        [_THINKING + _text(_INTERIM) + _call(0, "lookup") + _call(1, "other") + _CALLS],
        ["reasoning", "message", "function_call", "function_call"],
        _functions("lookup", "other"),
        effort=True,
    ),
}


@pytest.fixture
def run(openai_responses_impl, mock_inference_api, calc_server) -> Callable:
    async def _run(case: Case, stream: bool = True, **kwargs: Any) -> Any:
        turns = iter(case.turns)

        async def model(params: Any) -> Any:
            if not params.stream:  # the reasoning summary
                message = SimpleNamespace(content=_SUMMARY)
                return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

            async def chunks() -> Any:
                for chunk in next(turns):
                    yield chunk

            return chunks()

        mock_inference_api.openai_chat_completion.side_effect = model
        mock_inference_api.openai_chat_completions_with_reasoning.side_effect = model
        if case.effort:
            kwargs.setdefault("reasoning", OpenAIResponseReasoning(effort="medium"))
        result = await openai_responses_impl.create_openai_response(
            CreateResponseRequest(input="Hi", model="m", tools=case.tools, stream=stream, **kwargs)
        )
        return [json.loads(event.model_dump_json(exclude_none=True)) async for event in result] if stream else result

    return _run


async def _read_with_sdk(events: list[dict[str, Any]]) -> Any:
    """The final response as the SDK's stream() helper reads the events; it raises on numbering it cannot follow."""
    body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    transport = httpx2.MockTransport(
        lambda request: httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=body)
    )
    async with httpx2.AsyncClient(transport=transport) as http_client:
        client = AsyncOpenAI(api_key="none", base_url="http://ogx.test/v1", http_client=http_client)
        async with client.responses.stream(model="m", input="Hi") as stream:
            return await stream.get_final_response()


def _announced(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The announced items, after checking that each has the next index and that all its events use it."""
    items: list[dict[str, Any]] = []
    indexes: dict[str, int] = {}
    finished: list[str] = []
    for event in events:
        if event["type"] == "response.output_item.added":
            assert event["output_index"] == len(items)
            items.append(event["item"])
            indexes[event["item"]["id"]] = event["output_index"]
        elif "output_index" in event:
            item_id = event.get("item_id") or event["item"]["id"]
            assert event["output_index"] == indexes[item_id], event["type"]
            assert item_id not in finished, event["type"]
            if event["type"] == "response.output_item.done":
                finished.append(item_id)
    assert sorted(finished) == sorted(indexes)
    return items


@pytest.mark.parametrize("name", CASES)
async def test_items_keep_their_index_and_order(run: Callable, name: str) -> None:
    case = CASES[name]
    events = await run(case)

    items = _announced(events)
    assert [item["type"] for item in items] == case.announced
    assert [item["id"] for item in events[-1]["response"]["output"]] == [item["id"] for item in items]
    assert [event["sequence_number"] for event in events] == sorted({event["sequence_number"] for event in events})

    response = await _read_with_sdk(events)
    assert [item.type for item in response.output] == case.announced


@pytest.mark.parametrize("name", INTERIM_CASES)
async def test_interim_text_has_an_index_but_is_not_listed(run: Callable, mock_responses_store: Any, name: str) -> None:
    case = INTERIM_CASES[name]
    events = await run(case)

    items = _announced(events)
    assert [item["type"] for item in items] == case.announced
    interim = next(item["id"] for item in items if item["type"] == "message")
    listed = [item["id"] for item in items if item["id"] != interim]
    assert [item["id"] for item in events[-1]["response"]["output"]] == listed
    [done] = [e["item"] for e in events if e["type"] == "response.output_item.done" and e["item"]["id"] == interim]
    assert done["content"][0]["text"] == _INTERIM

    response = await _read_with_sdk(events)
    assert response.output_text == ("Hello" if case.announced[-1] == "message" else "")

    stored = [call.kwargs["response_object"] for call in mock_responses_store.upsert_response_object.call_args_list]
    assert stored
    assert all(_INTERIM not in response_object.model_dump_json() for response_object in stored)


async def test_interim_text_is_not_added_to_the_conversation(
    openai_responses_impl: Any, mock_conversations_api: Any, mock_responses_store: Any, run: Callable
) -> None:
    mock_conversations_api.list_items.return_value = SimpleNamespace(data=[], has_more=False, last_id=None)
    mock_responses_store.get_conversation_messages.return_value = None

    await run(INTERIM_CASES["text_mcp_call_answer"], conversation="conv_" + "0" * 48)

    items = mock_conversations_api.sync_items.await_args.args[1].items
    assert [item.type for item in items] == ["message", "mcp_list_tools", "mcp_call", "message"]
    assert all(_INTERIM not in item.model_dump_json() for item in items)


@pytest.mark.parametrize("name", [*CASES, *INTERIM_CASES])
async def test_response_without_streaming_lists_the_same_items(run: Callable, name: str) -> None:
    case = {**CASES, **INTERIM_CASES}[name]
    streamed = (await run(case))[-1]["response"]["output"]
    response = await run(case, stream=False)

    assert [item.type for item in response.output] == [item["type"] for item in streamed]


async def test_two_calls_with_the_same_id_stay_two_items(run: Callable) -> None:
    turn = _call(0, "lookup", "call_x") + _call(1, "other", "call_x") + _CALLS
    events = await run(Case([turn], [], _functions("lookup", "other")))

    items = _announced(events)
    assert [item["name"] for item in items] == ["lookup", "other"]
    assert [item["name"] for item in events[-1]["response"]["output"]] == ["lookup", "other"]


async def test_mcp_arguments_are_sent_as_mcp_events(run: Callable) -> None:
    """Only the first piece of a call carries its name; the later ones are still the MCP call's."""
    events = await run(CASES["thinking_mcp_call_thinking_answer"])

    assert not [event for event in events if event["type"].startswith("response.function_call_arguments")]
    deltas = [event["delta"] for event in events if event["type"] == "response.mcp_call.arguments.delta"]
    assert "".join(deltas) == '{"query":"q"}'


async def test_summary_comes_with_the_finished_reasoning_item(run: Callable) -> None:
    """The summary is written after the turn, so the reasoning item finishes after the message but keeps its place."""
    events = await run(CASES["thinking_answer"], reasoning=OpenAIResponseReasoning(effort="medium", summary="concise"))

    items = _announced(events)
    assert [item["type"] for item in items] == ["reasoning", "message"]
    output = events[-1]["response"]["output"]
    assert [item["id"] for item in output] == [item["id"] for item in items]
    assert output[0]["summary"][0]["text"] == _SUMMARY
    await _read_with_sdk(events)
