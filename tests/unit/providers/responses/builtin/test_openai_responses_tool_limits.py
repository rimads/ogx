# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import json
import time
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from ogx.providers.inline.responses.builtin.responses.streaming import (
    _MAX_SKIPPED_TURNS,
    _MAX_TOOL_CALLS_REACHED_PROMPT,
    _MAX_TOOL_CALLS_RETRY_PROMPT,
    parse_tool_limits,
)
from ogx_api import OpenAIUserMessageParam
from ogx_api.openai_responses import (
    OpenAIResponseInputToolFunction,
    OpenAIResponseInputToolMCP,
    OpenAIResponseInputToolWebSearch,
    OpenAIResponseToolLimitReached,
)
from ogx_api.responses.models import CreateResponseRequest
from ogx_api.tools import ToolInvocationResult
from tests.unit.providers.responses.builtin.test_openai_responses_agent import _offered_tool_names
from tests.unit.providers.responses.builtin.test_openai_responses_agent_capped import (
    _ANSWER,
    _TOOL_CALL_TEXT,
    _answer_text,
    _scripted_tool_calls,
)

_CALC_URL = "http://calc.example.com/mcp/calc"
_PAGE = ("web_search", '{"url":"https://example.com/a"}')
_FIND = ("web_search", '{"url":"https://example.com/a","query":"price"}')


async def _create_with_calc(
    openai_responses_impl,
    server_url=_CALC_URL,
    server_label="calc",
    stream=False,
    max_tool_calls=None,
    metadata=None,
):
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[
                OpenAIResponseInputToolWebSearch(type="web_search"),
                OpenAIResponseInputToolMCP(server_label=server_label, server_url=server_url, require_approval="never"),
            ],
            max_tool_calls=max_tool_calls,
            metadata=metadata,
            stream=stream,
        )
    )
    if not stream:
        return result
    events = [event async for event in result]
    return events[-1].response, events


def _calls_made(result):
    return [item.type for item in result.output if item.type in ("web_search_call", "mcp_call")]


def _limits_reached(result):
    return [
        (item.name, json.loads(item.arguments)["limit"]) for item in result.output if item.type == "tool_limit_reached"
    ]


def _skipped(call, tool_call_id):
    return [m for m in call.args[0].messages if getattr(m, "tool_call_id", None) == tool_call_id]


@pytest.mark.parametrize("stream", [False, True])
async def test_tool_limit_skips_later_calls_and_reports_once(
    openai_responses_impl, mock_inference_api, mock_responses_store, web_search_tool, calc_server, stream
):
    """Past calc's limit a call is skipped, one item names it, and the next turn still offers the other tool."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(["run_calculator"] * 3)

    created = await _create_with_calc(
        openai_responses_impl, stream=stream, metadata={"avey_tool_limits": "calc=2,web_search=5", "trace": "t1"}
    )
    result, events = created if stream else (created, [])

    assert calc_server.invoke.await_count == 2
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 4
    assert sorted(_offered_tool_names(calls[1])) == ["run_calculator", "web_search"]
    assert _offered_tool_names(calls[2]) == ["web_search"]
    assert "reached for: run_calculator" in calls[2].args[0].messages[-1].content
    assert _offered_tool_names(calls[3]) == ["web_search"]
    assert "reached for: run_calculator" in calls[3].args[0].messages[-1].content
    assert "calc call limit (2)" in _skipped(calls[3], "call_2_0")[0].content
    assert _calls_made(result) == ["mcp_call", "mcp_call"]
    assert _limits_reached(result) == [("calc", 2)]
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER
    assert result.metadata == {"trace": "t1"}
    stored = mock_responses_store.upsert_response_object.call_args.kwargs["response_object"]
    assert stored.metadata == {"trace": "t1"}
    assert _limits_reached(stored) == [("calc", 2)]
    if stream:
        item_events = [
            (e.type, e.output_index)
            for e in events
            if getattr(getattr(e, "item", None), "type", None) == "tool_limit_reached"
        ]
        index = next(i for i, item in enumerate(result.output) if item.type == "tool_limit_reached")
        assert item_events == [("response.output_item.added", index), ("response.output_item.done", index)]


async def test_max_tool_calls_still_caps_all_tools_with_tool_limits(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """A skip past a tool's own limit is not counted; max_tool_calls still stops every tool, with no limit item."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(
        ["run_calculator", ["run_calculator", "web_search"]]
    )

    result = await _create_with_calc(
        openai_responses_impl, max_tool_calls=2, metadata={"avey_tool_limits": "calc=1,web_search=5"}
    )

    assert calc_server.invoke.await_count == 1
    assert web_search_tool.invoke_tool.await_count == 1
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 3
    assert calls[2].args[0].tools is None
    assert calls[2].args[0].messages[-1].content == _MAX_TOOL_CALLS_REACHED_PROMPT
    assert _limits_reached(result) == [("calc", 1)]
    assert _calls_made(result) == ["mcp_call", "web_search_call"]


async def test_searches_and_page_reads_have_their_own_limits(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """A web_search call with a url counts as web_page; web_search stays offered until both are used up."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(
        ["web_search", ["web_search", _PAGE], [_FIND]]
    )

    result = await _create_with_calc(openai_responses_impl, metadata={"avey_tool_limits": "web_page=2,web_search=1"})

    assert web_search_tool.invoke_tool.await_count == 3
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 4
    for call in calls[:3]:
        assert sorted(_offered_tool_names(call)) == ["run_calculator", "web_search"]
    assert _offered_tool_names(calls[3]) == ["run_calculator"]
    for call in calls[1:3]:
        assert (
            call.args[0].messages[-1].content == "Web searches are used up for this response; you may still open pages."
        )
    assert "web_search call limit (1)" in _skipped(calls[2], "call_1_0")[0].content
    assert _limits_reached(result) == [("web_search", 1)]
    assert _calls_made(result) == ["web_search_call"] * 3
    assert result.status == "completed"


async def test_without_tool_limits_metadata_nothing_changes(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """No avey_tool_limits: every call runs, tools stay offered, no item, and the metadata is returned as sent."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(
        ["run_calculator"] * 3 + ["web_search"] * 3 + [[_PAGE]]
    )

    result = await _create_with_calc(openai_responses_impl, metadata={"trace": "t1"})

    assert calc_server.invoke.await_count == 3
    assert web_search_tool.invoke_tool.await_count == 4
    for call in mock_inference_api.openai_chat_completion.call_args_list:
        assert sorted(_offered_tool_names(call)) == ["run_calculator", "web_search"]
        assert not any(
            isinstance(m, OpenAIUserMessageParam) and "limit" in str(m.content) for m in call.args[0].messages
        )
    assert _limits_reached(result) == []
    assert result.metadata == {"trace": "t1"}


async def test_limit_nudge_names_the_tools_still_offered(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """With web_search used up and calc left, the nudge names calc instead of forbidding all tools."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([["web_search", _PAGE]])

    result = await _create_with_calc(openai_responses_impl, metadata={"avey_tool_limits": "web_page=1,web_search=1"})

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 2
    nudge = calls[1].args[0].messages[-1].content
    assert "Do not call any more tools" not in nudge
    assert "reached for: web_search" in nudge
    assert "You may still call: run_calculator" in nudge
    assert _limits_reached(result) == []
    assert _answer_text(result) == _ANSWER


async def test_capped_answer_retry_names_the_tools_still_offered(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """The tool-call-text retry also keeps calc available instead of saying all tools are off."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(
        ["web_search", ("text", _TOOL_CALL_TEXT)]
    )

    result = await _create_with_calc(openai_responses_impl, metadata={"avey_tool_limits": "web_page=0,web_search=1"})

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 3
    retry = calls[2].args[0].messages[-1].content
    assert retry != _MAX_TOOL_CALLS_RETRY_PROMPT
    assert "disabled for the rest of this response: web_search" in retry
    assert "You may still call: run_calculator" in retry
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER


async def test_mcp_calls_count_toward_max_tool_calls(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """No label is exempt: a soft-fail calc server shares max_tool_calls with web_search."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(["web_search", "run_calculator"])

    result = await _create_with_calc(openai_responses_impl, max_tool_calls=1)

    assert web_search_tool.invoke_tool.await_count == 1
    calc_server.invoke.assert_not_awaited()
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert calls[1].args[0].tools is None
    assert calls[1].args[0].messages[-1].content == _MAX_TOOL_CALLS_REACHED_PROMPT
    assert _calls_made(result) == ["web_search_call"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, {}),
        ("", {}),
        (
            "calc=100,file_search=5,medret=100,web_page=5,web_search=5",
            {"calc": 100, "file_search": 5, "medret": 100, "web_page": 5, "web_search": 5},
        ),
        (" calc = 3 ,bad,x=,=2,y=-1,z=1.5", {"calc": 3}),
        ("web_search=3, calc=50", {"web_search": 3, "calc": 50}),
        ("a=\u00b2,b=\uff12,c=2", {"c": 2}),
    ],
)
def test_parse_tool_limits(value, expected):
    assert parse_tool_limits(value) == expected


@pytest.mark.parametrize("stream", [False, True])
async def test_soft_fail_server_that_cannot_list_tools_is_dropped(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, stream
):
    """If a soft-fail server's tools cannot be listed, the request goes on without that server."""
    calc_server.list.side_effect = ConnectionError("calc is down")
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])

    with patch("ogx.providers.inline.responses.builtin.responses.streaming._mcp_soft_fail_total") as soft_fails:
        created = await _create_with_calc(openai_responses_impl, stream=stream)
    result, events = created if stream else (created, [])

    soft_fails.add.assert_called_once_with(1, {"server_label": "calc", "reason": "error"})

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 1
    assert _offered_tool_names(calls[0]) == ["web_search"]
    assert not any(item.type == "mcp_list_tools" for item in result.output)
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER
    if stream:
        assert [e.type for e in events if e.type.startswith("response.mcp_list_tools")] == [
            "response.mcp_list_tools.in_progress",
            "response.mcp_list_tools.failed",
        ]


@patch("ogx.providers.inline.responses.builtin.responses.streaming.validate_mcp_endpoint")
async def test_other_mcp_server_that_cannot_list_tools_still_fails_the_request(
    _mock_validate, openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """A server whose label is not listed still fails the request on a listing failure, even under a trusted URL."""
    calc_server.list.side_effect = ConnectionError("server is down")
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])

    with pytest.raises(ConnectionError, match="server is down"):
        await _create_with_calc(openai_responses_impl, server_label="docs")

    mock_inference_api.openai_chat_completion.assert_not_called()


@pytest.mark.parametrize(
    ("server_url", "failure"),
    [
        # Same host, port differs from the trusted prefix: the private-address check refuses it.
        ("http://calc.example.com:8081/mcp/calc", "validate"),
        ("http://other.example.com/mcp/calc", "list"),
    ],
)
async def test_listed_label_soft_fails_outside_the_trusted_prefix(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, caplog, server_url, failure
):
    """A listed label is dropped on a listing failure even when its server_url misses the trusted prefix."""
    validate = Mock(return_value=None, side_effect=ValueError("private address") if failure == "validate" else None)
    calc_server.list.side_effect = ConnectionError("calc is down")
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])

    with patch("ogx.providers.inline.responses.builtin.responses.streaming.validate_mcp_endpoint", validate):
        result = await _create_with_calc(openai_responses_impl, server_url=server_url)

    validate.assert_called_once()
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert _offered_tool_names(calls[0]) == ["web_search"]
    assert any("continuing without this server" in r.getMessage() for r in caplog.records)
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER


async def test_failed_mcp_call_returns_an_error_result(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """A failing MCP tool call becomes an error result fed back to the model; the response still completes."""
    calc_server.invoke.side_effect = RuntimeError("calc is down")
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(["run_calculator"])

    result = await _create_with_calc(openai_responses_impl)

    mcp_calls = [item for item in result.output if item.type == "mcp_call"]
    assert len(mcp_calls) == 1
    assert "calc is down" in (mcp_calls[0].error or "")
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 2
    assert len(_skipped(calls[1], "call_0_0")) == 1
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER


async def test_hanging_soft_fail_server_is_dropped_after_the_list_timeout(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, caplog
):
    """A soft-fail server that never answers tools/list is dropped once the list timeout passes."""
    openai_responses_impl.soft_fail_mcp_list_timeout_seconds = 0.05

    async def hang(**_kwargs):
        await asyncio.sleep(30)

    calc_server.list.side_effect = hang
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])

    started = time.monotonic()
    result = await _create_with_calc(openai_responses_impl)

    assert time.monotonic() - started < 2
    warnings = [r for r in caplog.records if "continuing without this server" in r.getMessage()]
    assert len(warnings) == 1
    assert "'server_label': 'calc'" in warnings[0].getMessage()
    assert "'timed_out': True" in warnings[0].getMessage()
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert _offered_tool_names(calls[0]) == ["web_search"]
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER


@patch("ogx.providers.inline.responses.builtin.responses.streaming.validate_mcp_endpoint")
async def test_list_timeout_does_not_apply_to_other_mcp_servers(
    _mock_validate, openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """A server that is not soft-fail keeps the client's own timeouts: a slow tools/list still completes."""
    openai_responses_impl.soft_fail_mcp_list_timeout_seconds = 0.01
    tools = calc_server.list.return_value

    async def slow(**_kwargs):
        await asyncio.sleep(0.2)
        return tools

    calc_server.list.side_effect = slow
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])

    result = await _create_with_calc(openai_responses_impl, server_label="docs")

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert sorted(_offered_tool_names(calls[0])) == ["run_calculator", "web_search"]
    assert any(item.type == "mcp_list_tools" for item in result.output)
    assert result.status == "completed"


@pytest.mark.parametrize("stream", [False, True])
async def test_a_search_past_its_limit_leaves_every_tool_with_calls_left(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, stream
):
    """After a turn with only a search past the limit, the calculator and page reads still run (AVEYCAAP-859)."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(
        ["web_search", "web_search", "run_calculator", [_PAGE]]
    )

    created = await _create_with_calc(
        openai_responses_impl, stream=stream, metadata={"avey_tool_limits": "calc=20,web_page=1,web_search=1"}
    )
    result = created[0] if stream else created

    assert web_search_tool.invoke_tool.await_count == 2
    assert calc_server.invoke.await_count == 1
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 5
    for call in calls[1:4]:
        assert sorted(_offered_tool_names(call)) == ["run_calculator", "web_search"]
        assert (
            call.args[0].messages[-1].content == "Web searches are used up for this response; you may still open pages."
        )
    assert _offered_tool_names(calls[4]) == ["run_calculator"]
    assert _calls_made(result) == ["web_search_call", "mcp_call", "web_search_call"]
    assert _limits_reached(result) == [("web_search", 1)]
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER


def _web_parameters(call):
    return next(
        (t["function"].get("parameters") for t in call.args[0].tools or [] if t["function"]["name"] == "web_search"),
        None,
    )


@pytest.mark.parametrize(
    "limits,turns,expected",
    [
        # (properties, required) of web_search on each model call; None once it is not offered.
        ("web_page=1,web_search=1", ["web_search", [_PAGE]], ["both", "page", None]),
        ("web_page=1,web_search=1", [[_PAGE], "web_search"], ["both", "search", None]),
        ("web_page=1,web_search=1", [["web_search", _PAGE]], ["both", None]),
        ("web_page=1,web_search=0", [[_PAGE]], ["page", None]),
        ("web_page=0,web_search=1", ["web_search"], ["search", None]),
        ("calc=5", ["web_search", [_PAGE]], ["both", "both", "both"]),
    ],
)
async def test_only_the_web_half_with_calls_left_is_offered(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, limits, turns, expected
):
    """web_search serves searches and page reads: a used-up half leaves its schema, and with both it is not offered."""
    schema = {"type": "object", "properties": {"query": {"type": "string"}, "url": {"type": "string"}}}
    openai_responses_impl.tool_groups_api.get_tool.return_value.input_schema = schema
    offered = {
        "both": schema,
        "page": {**schema, "required": ["url"]},
        "search": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        None: None,
    }
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(turns)

    result = await _create_with_calc(openai_responses_impl, metadata={"avey_tool_limits": limits})

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert [_web_parameters(call) for call in calls] == [offered[name] for name in expected]
    assert all("run_calculator" in _offered_tool_names(call) for call in calls)
    assert _limits_reached(result) == []
    assert _answer_text(result) == _ANSWER


async def test_the_limit_note_does_not_name_web_search_when_only_page_reads_are_left(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """With calc and the searches used up, the note offers page reads and never the name of the search tool."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([["web_search", "run_calculator"]])

    await _create_with_calc(openai_responses_impl, metadata={"avey_tool_limits": "calc=1,web_page=1,web_search=1"})

    messages = mock_inference_api.openai_chat_completion.call_args_list[1].args[0].messages
    notes = [m.content for m in messages[-2:]]
    assert "reached for: run_calculator" in notes[0]
    assert "You may still call: the tool that opens web pages." in notes[0]
    assert notes[1] == "Web searches are used up for this response; you may still open pages."
    assert not any("web_search" in note for note in notes)


async def test_a_web_search_that_cannot_read_pages_is_offered_unchanged(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """A provider's web_search without a url parameter keeps its schema when either limit is reached."""
    schema = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
    openai_responses_impl.tool_groups_api.get_tool.return_value.input_schema = schema
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(["web_search"])

    await _create_with_calc(openai_responses_impl, metadata={"avey_tool_limits": "web_page=1,web_search=1"})

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert [_web_parameters(call) for call in calls] == [schema, schema]


async def test_a_callers_own_web_search_function_is_offered_unchanged(
    openai_responses_impl, mock_inference_api, web_search_tool
):
    """The web limits are for the built-in tool, not for a caller's function of the same name."""
    schema = {"type": "object", "properties": {"query": {"type": "string"}, "url": {"type": "string"}}}
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])

    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[OpenAIResponseInputToolFunction(name="web_search", parameters=schema)],
            metadata={"avey_tool_limits": "web_page=1,web_search=0"},
        )
    )

    call = mock_inference_api.openai_chat_completion.call_args_list[0]
    assert _web_parameters(call) == schema


async def test_an_mcp_tool_named_web_search_is_offered_unchanged(
    openai_responses_impl, mock_inference_api, calc_server
):
    """An MCP server's web_search has that server's limit, not the web ones."""
    schema = {"type": "object", "properties": {"query": {"type": "string"}, "url": {"type": "string"}}}
    calc_server.list.return_value.data[0].name = "web_search"
    calc_server.list.return_value.data[0].input_schema = schema
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])

    await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[OpenAIResponseInputToolMCP(server_label="calc", server_url=_CALC_URL, require_approval="never")],
            metadata={"avey_tool_limits": "calc=5,web_page=1,web_search=0"},
        )
    )

    call = mock_inference_api.openai_chat_completion.call_args_list[0]
    assert _web_parameters(call) == schema


async def test_after_a_skipped_turn_with_no_tool_left_no_tool_is_offered(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """Once every tool is used up, no tool is offered, and one more call ends the response."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(
        ["web_search", ["run_calculator", _PAGE], "run_calculator"]
    )

    result = await _create_with_calc(
        openai_responses_impl, metadata={"avey_tool_limits": "calc=1,web_page=1,web_search=1"}
    )

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert calls[2].args[0].tools is None
    assert len(calls) == 3
    assert calc_server.invoke.await_count == 1
    assert result.status == "completed"


@pytest.mark.parametrize("stream", [False, True])
async def test_model_repeating_a_used_up_tool_must_answer_without_tools(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, stream
):
    """calc is still offered, so calling used-up web_search every turn would run to max_infer_iters without this."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(
        ["web_search"] * (1 + _MAX_SKIPPED_TURNS)
    )

    created = await _create_with_calc(
        openai_responses_impl, stream=stream, metadata={"avey_tool_limits": "web_page=0,web_search=1"}
    )
    result, events = created if stream else (created, [])

    assert web_search_tool.invoke_tool.await_count == 1
    calls = mock_inference_api.openai_chat_completion.call_args_list
    *earlier, last = calls
    assert len(calls) == 2 + _MAX_SKIPPED_TURNS
    for call in earlier[1:]:
        assert _offered_tool_names(call) == ["run_calculator"]
    assert last.args[0].tools is None
    assert last.args[0].tool_choice is None
    assert last.args[0].messages[-1].content == _MAX_TOOL_CALLS_REACHED_PROMPT
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER
    assert _limits_reached(result) == [("web_search", 1)]
    if stream:
        added = [
            e
            for e in events
            if e.type == "response.output_item.added" and getattr(e.item, "type", None) == "tool_limit_reached"
        ]
        assert len(added) == 1
        assert (added[0].item.name, added[0].item.arguments) == ("web_search", '{"limit": 1}')


@pytest.mark.parametrize("stream", [False, True])
async def test_server_call_on_the_answer_turn_is_not_run(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, stream
):
    """A server-side call on the answer turn is dropped: not run, not counted, and the response still completes."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(
        ["web_search"] * (1 + _MAX_SKIPPED_TURNS) + ["run_calculator"]
    )

    created = await _create_with_calc(
        openai_responses_impl, stream=stream, metadata={"avey_tool_limits": "web_page=0,web_search=1"}
    )
    result = created[0] if stream else created

    assert len(mock_inference_api.openai_chat_completion.call_args_list) == 2 + _MAX_SKIPPED_TURNS
    assert calc_server.invoke.await_count == 0
    assert _calls_made(result) == ["web_search_call"]
    assert result.status == "completed"


async def test_answer_turn_keeps_client_function_tools(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """Past max_tool_calls the answer turn still offers the caller's function, and a call to it is returned."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(
        ["web_search", "web_search", "get_weather"]
    )

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[
                OpenAIResponseInputToolWebSearch(type="web_search"),
                OpenAIResponseInputToolFunction(name="get_weather", parameters={"location": "string"}),
            ],
            max_tool_calls=1,
        )
    )

    assert web_search_tool.invoke_tool.await_count == 1
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 3
    assert _offered_tool_names(calls[2]) == ["get_weather"]
    assert calls[2].args[0].tool_choice == "auto"
    assert "You may still call: get_weather" in calls[2].args[0].messages[-1].content
    assert [item.name for item in result.output if item.type == "function_call"] == ["get_weather"]
    assert result.status == "completed"


async def test_page_nudge_when_only_page_reads_are_used_up(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """With page reads used up and searches left, the model is told it may still search."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([[_PAGE]])

    await _create_with_calc(openai_responses_impl, metadata={"avey_tool_limits": "web_page=1,web_search=5"})

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 2
    assert sorted(_offered_tool_names(calls[1])) == ["run_calculator", "web_search"]
    assert calls[1].args[0].messages[-1].content == "Opening pages is used up for this response; you may still search."


async def test_tool_limit_item_without_tool_and_limit_is_accepted_as_input(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """A proxy may strip tool and limit; the item sent back as input must still validate."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=[
                {"role": "user", "content": "Search"},
                {"type": "tool_limit_reached", "id": "tlr_1"},
                {"role": "user", "content": "Go on"},
            ],
            model="gpt-4o",
        )
    )

    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER


def _item_events(events):
    """(event type, item id) of every stream event that names an output item."""
    return [
        (e.type, getattr(e, "item_id", None) or e.item.id)
        for e in events
        if getattr(e, "item_id", None) or getattr(e, "item", None)
    ]


@pytest.mark.parametrize("stream", [False, True])
async def test_skipped_calls_leave_no_item_and_failed_page_reads_stay_visible(
    openai_responses_impl, mock_inference_api, web_search_tool, stream
):
    """Five searches, then searches past the limit next to page reads: only calls that ran are in the output.

    A page read that ran and failed is a real error and stays a failed web_search_call.
    """

    def page(n):
        return ("web_search", f'{{"url":"https://example.com/{n}"}}')

    async def invoke(tool_name, kwargs):
        if kwargs.get("url", "").endswith(("/1", "/2", "/3")):
            raise RuntimeError("page could not be read")
        return ToolInvocationResult(content="Search results")

    web_search_tool.invoke_tool.side_effect = invoke
    turns = [*["web_search"] * 5, ["web_search", page(1), "web_search", page(2), page(3), "web_search"]]
    turns += [[page(4), page(5), page(6)]]
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(turns)

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[OpenAIResponseInputToolWebSearch(type="web_search")],
            metadata={"avey_tool_limits": "web_search=5,web_page=5"},
            stream=stream,
        )
    )
    events = [event async for event in result] if stream else []
    result = events[-1].response if stream else result

    assert [(item.type, getattr(item, "status", None)) for item in result.output[:-1]] == [
        *[("web_search_call", "completed")] * 5,
        ("tool_limit_reached", "completed"),
        *[("web_search_call", "failed")] * 3,
        *[("web_search_call", "completed")] * 2,
        ("tool_limit_reached", "completed"),
    ]
    assert _limits_reached(result) == [("web_search", 5), ("web_page", 5)]
    assert web_search_tool.invoke_tool.await_count == 10
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER
    # The model is still told about each skipped call.
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert ["call limit" in m.content for m in _skipped(calls[6], "call_5_0")] == [True]
    assert ["call limit" in m.content for m in _skipped(calls[7], "call_6_2")] == [True]
    if stream:
        output_ids = {item.id for item in result.output}
        item_events = _item_events(events)
        assert {item_id for _, item_id in item_events} == output_ids
        # A call that ran sends its arguments after its item is added.
        first_id = result.output[0].id
        assert [kind for kind, item_id in item_events if item_id == first_id][:3] == [
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
        ]
        numbers = [e.sequence_number for e in events]
        assert numbers == sorted(set(numbers))


@pytest.mark.parametrize("stream", [False, True])
async def test_calls_past_max_tool_calls_leave_no_item(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, stream
):
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(
        [["web_search", "run_calculator", "web_search", "run_calculator"]]
    )

    created = await _create_with_calc(openai_responses_impl, stream=stream, max_tool_calls=2)
    result, events = created if stream else (created, [])

    assert _calls_made(result) == ["web_search_call", "mcp_call"]
    assert _limits_reached(result) == []
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER
    if stream:
        assert {item_id for _, item_id in _item_events(events)} == {item.id for item in result.output}


def test_tool_limit_item_output_shape():
    item = OpenAIResponseToolLimitReached(id="tlr_1", name="web_search", arguments=json.dumps({"limit": 5}))

    assert item.model_dump() == {
        "id": "tlr_1",
        "type": "tool_limit_reached",
        "status": "completed",
        "name": "web_search",
        "arguments": '{"limit": 5}',
    }


@pytest.mark.parametrize(
    "fields, expected_name, expected_arguments",
    [
        ({"status": "completed", "name": "web_search", "arguments": '{"limit": 5}'}, "web_search", '{"limit": 5}'),
        ({"tool": "web_search", "limit": 5}, "web_search", '{"limit": 5}'),
        ({}, None, None),
    ],
    ids=["new_shape", "old_shape", "neither"],
)
def test_tool_limit_item_input_shapes(fields, expected_name, expected_arguments):
    item = OpenAIResponseToolLimitReached.model_validate({"type": "tool_limit_reached", "id": "tlr_1", **fields})

    dumped = item.model_dump()
    assert (dumped["name"], dumped["arguments"], dumped["status"]) == (expected_name, expected_arguments, "completed")
    assert "tool" not in dumped and "limit" not in dumped


@pytest.mark.parametrize("limit", ["five", 1.5, True, [5]])
def test_tool_limit_item_old_shape_rejects_non_integer_limit(limit):
    with pytest.raises(ValidationError):
        OpenAIResponseToolLimitReached.model_validate(
            {"type": "tool_limit_reached", "id": "tlr_1", "tool": "web_search", "limit": limit}
        )


async def test_tool_limit_item_old_shape_is_accepted_as_input(
    openai_responses_impl, mock_inference_api, web_search_tool
):
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=[
                {"role": "user", "content": "Search"},
                {"type": "tool_limit_reached", "id": "tlr_1", "tool": "web_search", "limit": 1},
                {"role": "user", "content": "Go on"},
            ],
            model="gpt-4o",
        )
    )

    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER
