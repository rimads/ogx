# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""A round's web calls run at the same time, yet the stream and every model turn match running them one by one."""

import asyncio
import json
import re
import uuid
from unittest.mock import patch

import pytest
from openai.types.chat.chat_completion_chunk import (
    ChatCompletionChunk,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from opentelemetry import baggage, context, trace

from ogx.providers.inline.responses.builtin.responses import streaming
from ogx.providers.inline.responses.builtin.responses import tool_executor as tool_executor_module
from ogx_api import OpenAIToolMessageParam
from ogx_api.common.errors import InvalidParameterError
from ogx_api.openai_responses import (
    OpenAIResponseInputToolFileSearch,
    OpenAIResponseInputToolMCP,
    OpenAIResponseInputToolWebSearch,
    WebSearchActionOpenPage,
)
from ogx_api.responses.models import CreateResponseRequest
from ogx_api.tools import ListToolDefsResponse, ToolDef, ToolInvocationResult

Orchestrator = streaming.StreamingResponseOrchestrator
PARALLEL = Orchestrator._coordinate_tool_execution
_CALC_URL = "http://calc.example.com/mcp/calc"
_ANSWER = "The answer."


async def _sequential(
    self,
    function_tool_calls,
    non_function_tool_calls,
    crd,
    output_messages,
    next_turn_messages,
    approval_request_id=None,
):
    """Reference: the loop as it was before web calls overlapped, one call at a time."""
    tool_call_item_ids = crd.tool_call_item_ids if crd else {}
    response_tool_calls = crd.tool_calls if crd else {}
    for tool_call in non_function_tool_calls:
        limit_key = self._tool_limit_key(tool_call.function.name, tool_call.function.arguments)
        if limit_key is not None and self._limit_reached(limit_key):
            limit = self.tool_limits[limit_key]
            next_turn_messages.append(
                OpenAIToolMessageParam(
                    content=f"Tool call skipped: the {limit_key} call limit ({limit}) for this response "
                    "was reached. Answer without it.",
                    tool_call_id=tool_call.id,
                )
            )
            if limit_key not in self.tool_limits_reported:
                self.tool_limits_reported.add(limit_key)
                async for event in self._add_tool_limit_reached(limit_key, limit, output_messages):
                    yield event
            continue
        if self.max_tool_calls is not None and self.accumulated_builtin_tool_calls >= self.max_tool_calls:
            next_turn_messages.append(
                OpenAIToolMessageParam(
                    content=f"Tool call skipped: maximum tool calls limit ({self.max_tool_calls}) reached.",
                    tool_call_id=tool_call.id,
                )
            )
            continue
        item_id = None
        held_events = []
        for index, candidate in tool_call_item_ids.items():
            response_tool_call = response_tool_calls.get(index)
            if response_tool_call and response_tool_call.id == tool_call.id:
                item_id = candidate
                if crd:
                    held_events = crd.held_argument_events.get(index, [])
                break
        item_id = item_id or f"tc_{uuid.uuid4()}"
        self.sequence_number += 1
        name = tool_call.function.name
        if name and name in self.mcp_tool_to_server:
            item = streaming.OpenAIResponseOutputMessageMCPCall(
                arguments="",
                name=name,
                id=item_id,
                server_label=self.mcp_tool_to_server[name].server_label,
                approval_request_id=approval_request_id,
            )
        elif name == "web_search":
            item = streaming.OpenAIResponseOutputMessageWebSearchToolCall(id=item_id, status="in_progress")
        elif name == "file_search":
            item = streaming.OpenAIResponseOutputMessageFileSearchToolCall(
                id=item_id, status="in_progress", queries=[tool_call.function.arguments or ""]
            )
        else:
            raise ValueError(f"Unsupported tool call: {name}")
        yield streaming.OpenAIResponseObjectStreamResponseOutputItemAdded(
            response_id=self.response_id,
            item=item,
            output_index=len(output_messages),
            sequence_number=self.sequence_number,
        )
        for held_event in held_events:
            self.sequence_number += 1
            yield held_event.model_copy(
                update={"sequence_number": self.sequence_number, "output_index": len(output_messages)}
            )
        log = message = None
        self.tool_calls_attempted += 1
        async for result in self.tool_executor.execute_tool_call(
            tool_call, self.ctx, self.sequence_number, len(output_messages), item_id, self.mcp_tool_to_server
        ):
            if result.stream_event:
                self.sequence_number = result.sequence_number
                yield result.stream_event
            if result.final_output_message is not None:
                log, message = result.final_output_message, result.final_input_message
                self.sequence_number = result.sequence_number
                if result.citation_files:
                    self.citation_files.update(result.citation_files)
        if log:
            if isinstance(log, streaming.OpenAIResponseOutputMessageMCPCall):
                log.approval_request_id = approval_request_id
            output_messages.append(log)
            self.sequence_number += 1
            yield streaming.OpenAIResponseObjectStreamResponseOutputItemDone(
                response_id=self.response_id,
                item=log,
                output_index=len(output_messages) - 1,
                sequence_number=self.sequence_number,
            )
        if message:
            next_turn_messages.append(message)
        self.accumulated_builtin_tool_calls += 1
        if limit_key:
            self.tool_calls_by_key[limit_key] = self.tool_calls_by_key.get(limit_key, 0) + 1
    async for event in PARALLEL(
        self, function_tool_calls, [], crd, output_messages, next_turn_messages, approval_request_id
    ):
        yield event


async def _added_events_first(self, *args):
    """A broken variant: every output_item.added of the round is sent before anything else."""
    events = [event async for event in PARALLEL(self, *args)]
    added = [e for e in events if e.type == "response.output_item.added"]
    for event in added + [e for e in events if e.type != "response.output_item.added"]:
        yield event


def _web(query):
    return ("web_search", json.dumps({"query": query}))


def _page(host, query=None):
    args = {"url": f"https://{host}.example.com/a"}
    if query:
        args["query"] = query
    return ("web_search", json.dumps(args))


def _scripted(turns):
    """Plays turns[i] on the i-th model call, then answers. A call is (name, arguments) or (name, arguments, id)."""
    count = {"n": 0}

    def fake_inference(params):
        index = count["n"]
        count["n"] += 1
        calls = turns[index] if index < len(turns) else None

        async def stream():
            if calls is None:
                delta = ChoiceDelta(role="assistant", content=_ANSWER)
                finish = "stop"
            else:
                delta = ChoiceDelta(
                    role="assistant",
                    tool_calls=[
                        ChoiceDeltaToolCall(
                            index=i,
                            id=call[2] if len(call) > 2 else f"call_{index}_{i}",
                            function=ChoiceDeltaToolCallFunction(name=call[0], arguments=call[1]),
                        )
                        for i, call in enumerate(calls)
                    ],
                )
                finish = "tool_calls"
            yield ChatCompletionChunk(
                id="chunk",
                choices=[Choice(index=0, delta=delta, finish_reason=finish)],
                created=1234567890,
                model="gpt-4o",
                object="chat.completion.chunk",
            )

        return stream()

    return fake_inference


class FakeWeb:
    """A web tool with a delay per query, counting how many calls run at once."""

    def __init__(self, delays=None, default=0.01):
        self.delays = delays or {}
        self.default = default
        self.running = 0
        self.max_running = 0
        self.started = 0
        self.finished = 0
        self.cancelled = 0
        self.seen = []

    async def invoke(self, tool_name, kwargs, **_):
        key = kwargs.get("url") or kwargs.get("query")
        self.started += 1
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        self.seen.append((key, baggage.get_baggage("user"), trace.get_current_span().get_span_context().span_id))
        try:
            await asyncio.sleep(self.delays.get(key, self.default))
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            self.running -= 1
        self.finished += 1
        if key == "boom":
            raise RuntimeError("search backend down")
        if key == "badparam":
            raise InvalidParameterError("ranking", "x", "not allowed")
        if key == "busy":
            return ToolInvocationResult(content="busy", error_code=1, error_message="busy")
        if kwargs.get("url"):
            return ToolInvocationResult(
                content=f"page {key}",
                metadata={"query": key, "sources": [], "action": WebSearchActionOpenPage(type="open_page", url=key)},
            )
        return ToolInvocationResult(
            content=f"results for {key}",
            metadata={
                "query": key,
                "sources": [
                    {"url": f"https://{key}.example.com/a", "title": f"{key} A"},
                    {"url": "https://shared.example.com/", "title": "Shared"},
                    {"url": f"https://{key}.example.com/b", "title": f"{key} B"},
                ],
            },
        )


_ID = re.compile(r"\b(?:resp|tc|tlr|msg|rs|fc|mcp_list|approval)[_-][0-9a-fA-F-]{8,}\b")


def _normalize(obj):
    text = json.dumps(obj, default=str, sort_keys=True)
    ids: dict[str, str] = {}
    text = _ID.sub(lambda m: ids.setdefault(m.group(0), f"ID{len(ids)}"), text)
    text = re.sub(r'"(created_at|completed_at)": \d+', r'"\1": 0', text)
    return json.loads(text)


def _tools(mcp=False, file_search=False):
    tools: list = [OpenAIResponseInputToolWebSearch(type="web_search")]
    if mcp:
        tools.append(OpenAIResponseInputToolMCP(server_label="calc", server_url=_CALC_URL, require_approval="never"))
    if file_search:
        tools.append(OpenAIResponseInputToolFileSearch(type="file_search", vector_store_ids=["vs_1"]))
    return tools


async def _fake_file_search(self, query, **_):
    await asyncio.sleep(0.02)
    return ToolInvocationResult(content=f"file results for {query}")


async def _run(
    impl,
    inference,
    runtime,
    turns,
    coordinate,
    delays,
    metadata=None,
    max_tool_calls=None,
    mcp=False,
    file_search=False,
    mcp_server=None,
    mcp_web_search=False,
) -> dict:
    web = FakeWeb(delays)
    runtime.invoke_tool.side_effect = web.invoke
    inference.openai_chat_completion.reset_mock()
    inference.openai_chat_completion.side_effect = _scripted(turns)
    if mcp_web_search:
        mcp_server.list.return_value = ListToolDefsResponse(
            data=[ToolDef(name=name, description=name, input_schema={}) for name in ("run_calculator", "web_search")]
        )
    events, error = [], None
    with (
        patch.object(Orchestrator, "_coordinate_tool_execution", coordinate),
        patch.object(tool_executor_module.ToolExecutor, "_execute_file_search_via_vector_store", _fake_file_search),
    ):
        try:
            stream = await impl.create_openai_response(
                CreateResponseRequest(
                    input="q",
                    model="gpt-4o",
                    tools=_tools(mcp=mcp, file_search=file_search),
                    stream=True,
                    metadata=metadata,
                    max_tool_calls=max_tool_calls,
                )
            )
            async for event in stream:
                events.append(event)
        except Exception as e:
            error = e
    model_turns = [
        [m.model_dump() for m in c.args[0].messages] for c in inference.openai_chat_completion.call_args_list
    ]
    return {
        "events": _normalize([e.model_dump() for e in events]),
        "turns": _normalize(model_turns),
        "error": repr(error),
        "web": web,
    }


# Slower calls first, so they finish in reverse order.
_REVERSE = {"q0": 0.06, "q1": 0.05, "q2": 0.04, "q3": 0.03, "q4": 0.02, "q5": 0.01, "https://pg.example.com/a": 0.05}

SCENARIOS = {
    "reverse_finish": dict(turns=[[_web(f"q{i}") for i in range(4)]]),
    "six_calls": dict(turns=[[_web(f"q{i}") for i in range(6)]], metadata={"avey_tool_limits": "web_search=10"}),
    "six_calls_web_limit_5": dict(
        turns=[[_web(f"q{i}") for i in range(6)]], metadata={"avey_tool_limits": "web_search=5"}
    ),
    "limit_skip_mid_round": dict(
        turns=[[_web("q0"), _web("q1"), _page("pg"), _web("q2")]], metadata={"avey_tool_limits": "web_search=1"}
    ),
    "max_tool_calls_3_of_5": dict(turns=[[_web(f"q{i}") for i in range(5)]], max_tool_calls=3),
    "mixed_web_and_mcp": dict(
        turns=[[_web("q0"), ("run_calculator", "{}"), _web("q1"), ("run_calculator", "{}"), _web("q2")]],
        mcp=True,
        metadata={"avey_tool_limits": "calc=1"},
    ),
    "generic_error_and_busy": dict(turns=[[_web("q0"), _web("boom"), _web("busy"), _web("q2")]]),
    "invalid_parameter": dict(turns=[[_web("q0"), _web("badparam"), _web("q2")]]),
    "bad_json_arguments": dict(turns=[[_web("q0"), ("web_search", '{"query":'), ("web_search", "[1]"), _web("q2")]]),
    "page_opened_with_its_search": dict(turns=[[_page("q0"), _web("q0"), _page("q0"), _web("q1")]]),
    "two_rounds": dict(turns=[[_web("q0"), _web("q1")], [_web("q2"), _web("q3"), _page("q0")]]),
    "all_skipped_then_answer": dict(
        turns=[[_web("q0")], [_web("q1"), _web("q2")], [_web("q3")]], metadata={"avey_tool_limits": "web_search=1"}
    ),
    "call_missing_its_id": dict(turns=[[_web("q0"), ("web_search", '{"query":"q1"}', ""), _web("q2")]]),
    "file_search_between_web_calls": dict(
        turns=[[_web("q0"), ("file_search", '{"query":"doc"}'), _web("q1"), _web("q2")]], file_search=True
    ),
    "mcp_server_provides_web_search": dict(
        turns=[[_web("q0"), ("run_calculator", "{}"), _web("q1"), _web("q2")]], mcp=True, mcp_web_search=True
    ),
    "cap_across_rounds": dict(
        turns=[[_web("q0"), _web("q1")], [_web("q2"), _web("q3")], [_web("q4"), _web("q5")]], max_tool_calls=3
    ),
}


@pytest.mark.parametrize("name", list(SCENARIOS))
async def test_stream_and_model_turns_match_one_at_a_time(
    openai_responses_impl, mock_inference_api, mock_tool_runtime_api, web_search_tool, calc_server, name
):
    scenario = SCENARIOS[name]
    args = (openai_responses_impl, mock_inference_api, mock_tool_runtime_api)
    expected = await _run(*args, coordinate=_sequential, delays=_REVERSE, mcp_server=calc_server, **scenario)
    actual = await _run(*args, coordinate=PARALLEL, delays=_REVERSE, mcp_server=calc_server, **scenario)

    assert actual["error"] == expected["error"]
    assert actual["events"] == expected["events"]
    assert actual["turns"] == expected["turns"]
    assert actual["web"].max_running <= streaming._MAX_CONCURRENT_WEB_CALLS
    # These rounds leave at most one web call to run, so nothing overlaps.
    if name == "mcp_server_provides_web_search":
        assert actual["web"].started == 0
    elif name not in ("limit_skip_mid_round", "all_skipped_then_answer"):
        assert actual["web"].max_running > 1


async def test_comparison_catches_reordered_events(
    openai_responses_impl, mock_inference_api, mock_tool_runtime_api, web_search_tool
):
    args = (openai_responses_impl, mock_inference_api, mock_tool_runtime_api)
    scenario = SCENARIOS["reverse_finish"]
    expected = await _run(*args, coordinate=_sequential, delays=_REVERSE, **scenario)
    reordered = await _run(*args, coordinate=_added_events_first, delays=_REVERSE, **scenario)

    assert reordered["turns"] == expected["turns"]
    assert reordered["events"] != expected["events"]


@pytest.mark.parametrize(("calls", "most_at_once"), [(6, 3), (2, 2), (1, 1)])
async def test_web_calls_run_at_once_up_to_three(
    openai_responses_impl, mock_inference_api, mock_tool_runtime_api, web_search_tool, calls, most_at_once
):
    result = await _run(
        openai_responses_impl,
        mock_inference_api,
        mock_tool_runtime_api,
        turns=[[_web(f"q{i}") for i in range(calls)]],
        coordinate=PARALLEL,
        delays={},
        metadata={"avey_tool_limits": "web_search=10"},
    )

    assert result["web"].started == calls
    assert result["web"].max_running == most_at_once


@pytest.mark.parametrize(
    ("scenario", "metadata", "max_tool_calls", "run", "skipped"),
    [
        ("six_calls_web_limit_5", {"avey_tool_limits": "web_search=5"}, None, 5, ["call_0_5"]),
        ("web_limit_1_mid_round", {"avey_tool_limits": "web_search=1"}, None, 2, ["call_0_1", "call_0_3"]),
        ("max_tool_calls_3_of_5", None, 3, 3, ["call_0_3", "call_0_4"]),
    ],
)
async def test_limits_skip_the_same_calls(
    openai_responses_impl,
    mock_inference_api,
    mock_tool_runtime_api,
    web_search_tool,
    scenario,
    metadata,
    max_tool_calls,
    run,
    skipped,
):
    turns = {
        "six_calls_web_limit_5": [[_web(f"q{i}") for i in range(6)]],
        "web_limit_1_mid_round": [[_web("q0"), _web("q1"), _page("pg"), _web("q2")]],
        "max_tool_calls_3_of_5": [[_web(f"q{i}") for i in range(5)]],
    }[scenario]
    result = await _run(
        openai_responses_impl,
        mock_inference_api,
        mock_tool_runtime_api,
        turns=turns,
        coordinate=PARALLEL,
        delays=_REVERSE,
        metadata=metadata,
        max_tool_calls=max_tool_calls,
    )

    assert result["web"].started == run
    tool_messages = [m for m in result["turns"][1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages if "Tool call skipped" in str(m["content"])] == skipped


async def test_mcp_limit_with_web_calls(
    openai_responses_impl, mock_inference_api, mock_tool_runtime_api, web_search_tool, calc_server
):
    turns = [[_web("q0"), ("run_calculator", "{}"), _web("q1"), ("run_calculator", "{}"), _web("q2")]]
    result = await _run(
        openai_responses_impl,
        mock_inference_api,
        mock_tool_runtime_api,
        turns=turns,
        coordinate=PARALLEL,
        delays=_REVERSE,
        metadata={"avey_tool_limits": "calc=1"},
        mcp=True,
    )

    assert result["web"].started == 3
    assert calc_server.invoke.await_count == 1
    added = [e["item"]["type"] for e in result["events"] if e["type"] == "response.output_item.added"]
    assert added[1:-1] == ["web_search_call", "mcp_call", "web_search_call", "tool_limit_reached", "web_search_call"]


async def test_failed_call_leaves_the_others_alone(
    openai_responses_impl, mock_inference_api, mock_tool_runtime_api, web_search_tool
):
    result = await _run(
        openai_responses_impl,
        mock_inference_api,
        mock_tool_runtime_api,
        turns=[[_web("q0"), _web("boom"), _web("q1")]],
        coordinate=PARALLEL,
        delays={"q0": 0.05, "boom": 0.01, "q1": 0.05},
    )

    web = result["web"]
    assert (web.started, web.finished, web.cancelled) == (3, 3, 0)
    done = [e["item"] for e in result["events"] if e["type"] == "response.output_item.done"]
    assert [item["status"] for item in done if item["type"] == "web_search_call"] == [
        "completed",
        "failed",
        "completed",
    ]
    assert result["events"][-1]["type"] == "response.completed"


async def test_invalid_parameter_is_raised_at_its_call(
    openai_responses_impl, mock_inference_api, mock_tool_runtime_api, web_search_tool
):
    for stream in (True, False):
        mock_tool_runtime_api.invoke_tool.side_effect = FakeWeb().invoke
        mock_inference_api.openai_chat_completion.side_effect = _scripted([[_web("q0"), _web("badparam"), _web("q1")]])
        request = CreateResponseRequest(input="q", model="gpt-4o", tools=_tools(), stream=stream)
        with pytest.raises(InvalidParameterError):
            result = await openai_responses_impl.create_openai_response(request)
            if stream:
                async for _ in result:
                    pass


async def _start_stream(impl, inference, runtime, calls, hold):
    web = FakeWeb(default=hold)
    runtime.invoke_tool.side_effect = web.invoke
    inference.openai_chat_completion.side_effect = _scripted([[_web(f"q{i}") for i in range(calls)]])
    stream = await impl.create_openai_response(
        CreateResponseRequest(
            input="q",
            model="gpt-4o",
            tools=_tools(),
            stream=True,
            metadata={"avey_tool_limits": "web_search=10"},
        )
    )
    return stream, web


@pytest.fixture
def created_tasks(monkeypatch):
    tasks: list[asyncio.Task] = []
    create_task = asyncio.create_task

    def recording_create_task(coro, **kwargs):
        task = create_task(coro, **kwargs)
        if coro.__qualname__.endswith("._run_web_call"):
            tasks.append(task)
        return task

    monkeypatch.setattr(streaming.asyncio, "create_task", recording_create_task)
    return tasks


async def _read_until_searching(stream):
    async for event in stream:
        if event.type == "response.web_search_call.searching":
            return


async def test_closing_the_stream_cancels_the_round(
    openai_responses_impl, mock_inference_api, mock_tool_runtime_api, web_search_tool, created_tasks
):
    stream, web = await _start_stream(openai_responses_impl, mock_inference_api, mock_tool_runtime_api, 6, hold=5)
    await _read_until_searching(stream)
    await asyncio.sleep(0.01)
    await stream.aclose()

    assert len(created_tasks) == 6
    assert all(task.done() for task in created_tasks)
    assert (web.started, web.cancelled) == (3, 3)


async def test_cancelling_the_consumer_mid_call_cancels_the_round(
    openai_responses_impl, mock_inference_api, mock_tool_runtime_api, web_search_tool, created_tasks
):
    stream, web = await _start_stream(openai_responses_impl, mock_inference_api, mock_tool_runtime_api, 6, hold=5)

    async def consume():
        async for _ in stream:
            pass

    consumer = asyncio.create_task(consume())
    while web.started < 3:
        await asyncio.sleep(0.01)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert len(created_tasks) == 6
    assert all(task.done() for task in created_tasks)
    assert (web.started, web.cancelled) == (3, 3)


async def test_cancelling_a_consumer_paused_between_events_cancels_the_round(
    openai_responses_impl, mock_inference_api, mock_tool_runtime_api, web_search_tool, created_tasks
):
    """The stream is paused at a yield, so only the consumer's close reaches it."""
    stream, web = await _start_stream(openai_responses_impl, mock_inference_api, mock_tool_runtime_api, 6, hold=5)
    paused = asyncio.Event()

    async def consume():
        try:
            async for event in stream:
                if event.type == "response.web_search_call.searching":
                    paused.set()
                    await asyncio.sleep(10)
        finally:
            await stream.aclose()

    consumer = asyncio.create_task(consume())
    await paused.wait()
    while web.started < 3:
        await asyncio.sleep(0.01)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert len(created_tasks) == 6
    assert all(task.done() for task in created_tasks)
    assert (web.started, web.cancelled) == (3, 3)


async def test_abandoned_stream_finishes_its_calls_and_closes_cleanly(
    openai_responses_impl, mock_inference_api, mock_tool_runtime_api, web_search_tool, created_tasks
):
    """A consumer that stops reading lets the round's calls finish; closing it later leaves nothing behind."""
    stream, web = await _start_stream(openai_responses_impl, mock_inference_api, mock_tool_runtime_api, 4, hold=0.02)
    await _read_until_searching(stream)
    await asyncio.sleep(0.1)

    assert len(created_tasks) == 4
    assert all(task.done() and not task.cancelled() for task in created_tasks)
    assert (web.finished, web.cancelled) == (4, 0)

    await stream.aclose()

    assert all(task.done() for task in created_tasks)
    assert web.started == 4


async def test_concurrent_responses_keep_their_own_context(
    openai_responses_impl, mock_inference_api, mock_tool_runtime_api, web_search_tool, monkeypatch
):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tool_executor_module, "tracer", provider.get_tracer("test"))
    tracer = provider.get_tracer("test")

    web = FakeWeb(default=0.05)
    mock_tool_runtime_api.invoke_tool.side_effect = web.invoke

    def fake_inference(params):
        user = params.messages[0].content
        answered = any(m.role == "tool" for m in params.messages)
        return _scripted([] if answered else [[_web(f"{user}{i}") for i in range(3)]])(params)

    mock_inference_api.openai_chat_completion.side_effect = fake_inference

    async def respond(user):
        with tracer.start_as_current_span(f"request {user}") as span:
            token = context.attach(baggage.set_baggage("user", user))
            try:
                stream = await openai_responses_impl.create_openai_response(
                    CreateResponseRequest(input=user, model="gpt-4o", tools=_tools(), stream=True)
                )
                async for _ in stream:
                    pass
            finally:
                context.detach(token)
        return span.get_span_context().span_id

    request_spans = dict(zip(("a", "b"), await asyncio.gather(respond("a"), respond("b")), strict=True))

    assert web.max_running > 3
    assert sorted((query[0], user) for query, user, _ in web.seen) == [("a", "a")] * 3 + [("b", "b")] * 3
    tool_spans = [s for s in exporter.get_finished_spans() if s.name == "execute_tool web_search"]
    assert len(tool_spans) == 6
    by_span = {s.context.span_id: s for s in tool_spans}
    for _, user, span_id in web.seen:
        assert by_span[span_id].parent.span_id == request_spans[user]


async def test_mcp_and_file_search_never_overlap(
    openai_responses_impl, mock_inference_api, mock_tool_runtime_api, web_search_tool, calc_server, monkeypatch
):
    state = {"running": 0, "max": 0, "order": []}

    async def exclusive(label):
        state["running"] += 1
        state["max"] = max(state["max"], state["running"])
        state["order"].append(label)
        await asyncio.sleep(0.03)
        state["running"] -= 1

    async def calc(**_):
        await exclusive("calc")
        return ToolInvocationResult(content="42")

    async def file_search(self, **_):
        await exclusive("file_search")
        return ToolInvocationResult(content="file results")

    calc_server.invoke.side_effect = calc
    monkeypatch.setattr(tool_executor_module.ToolExecutor, "_execute_file_search_via_vector_store", file_search)
    web = FakeWeb(default=0.05)
    mock_tool_runtime_api.invoke_tool.side_effect = web.invoke
    mock_inference_api.openai_chat_completion.side_effect = _scripted(
        [[_web("q0"), ("run_calculator", "{}"), _web("q1"), ("file_search", '{"query":"doc"}')]]
    )

    stream = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input="q", model="gpt-4o", tools=_tools(mcp=True, file_search=True), stream=True)
    )
    events = [event async for event in stream]

    assert state["max"] == 1
    assert state["order"] == ["calc", "file_search"]
    assert web.max_running == 2
    added = [e.item.type for e in events if e.type == "response.output_item.added"]
    assert added == ["mcp_list_tools", "web_search_call", "mcp_call", "web_search_call", "file_search_call", "message"]


async def test_web_search_from_an_mcp_server_runs_one_at_a_time(
    openai_responses_impl, mock_inference_api, mock_tool_runtime_api, web_search_tool, calc_server
):
    state = {"running": 0, "max": 0, "calls": 0}

    async def invoke(**_):
        state["running"] += 1
        state["calls"] += 1
        state["max"] = max(state["max"], state["running"])
        await asyncio.sleep(0.02)
        state["running"] -= 1
        return ToolInvocationResult(content="mcp result")

    calc_server.invoke.side_effect = invoke
    result = await _run(
        openai_responses_impl,
        mock_inference_api,
        mock_tool_runtime_api,
        turns=[[_web("q0"), _web("q1"), _web("q2")]],
        coordinate=PARALLEL,
        delays={},
        mcp=True,
        mcp_server=calc_server,
        mcp_web_search=True,
    )

    assert result["web"].started == 0
    assert (state["calls"], state["max"]) == (3, 1)
    added = [e["item"]["type"] for e in result["events"] if e["type"] == "response.output_item.added"]
    assert added == ["mcp_list_tools", "mcp_call", "mcp_call", "mcp_call", "message"]
