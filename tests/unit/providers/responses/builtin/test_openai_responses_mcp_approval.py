# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from ogx.providers.utils.responses.responses_store import _OpenAIResponseObjectWithInputAndMessages
from ogx_api import InvalidParameterError
from ogx_api.openai_responses import (
    OpenAIResponseInputToolMCP,
    OpenAIResponseMCPApprovalRequest,
    OpenAIResponseMCPApprovalResponse,
    OpenAIResponseMessage,
    OpenAIResponseOutputMessageMCPCall,
)
from ogx_api.responses.models import CreateResponseRequest
from ogx_api.tools import ListToolDefsResponse, ToolDef, ToolInvocationResult
from tests.unit.providers.responses.builtin.test_openai_responses_agent_capped import (
    _ANSWER,
    _answer_text,
    _scripted_tool_calls,
)

_CALC_URL = "http://calc.example.com/mcp/calc"
_ASKED = '{"expression":"2+2"}'
_OTHER = '{"expression":"3+3"}'


@pytest.fixture
def calc_server(openai_responses_impl):
    """A calc MCP server whose one tool needs approval."""
    openai_responses_impl.tool_executor.trusted_mcp_url_prefixes = ["http://calc.example.com/mcp/"]
    list_patch = patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
    invoke_patch = patch("ogx.providers.utils.tools.mcp.invoke_mcp_tool", new_callable=AsyncMock)
    with list_patch as mock_list, invoke_patch as mock_invoke:
        mock_list.return_value = ListToolDefsResponse(
            data=[ToolDef(name="run_calculator", description="Run a calculator", input_schema={})]
        )
        mock_invoke.return_value = ToolInvocationResult(content="4")
        yield SimpleNamespace(list=mock_list, invoke=mock_invoke)


def _calc_tool(server_label="calc", **kwargs):
    return OpenAIResponseInputToolMCP(
        server_label=server_label, server_url=_CALC_URL, require_approval="always", **kwargs
    )


async def _create(impl, stream=False, **kwargs):
    kwargs.setdefault("tools", [_calc_tool()])
    result = await impl.create_openai_response(CreateResponseRequest(model="gpt-4o", stream=stream, **kwargs))
    if not stream:
        return result, []
    events = [event async for event in result]
    return events[-1].response, events


async def _ask_for_approval(impl, mock_inference_api, mock_responses_store, later_turns=()):
    """Turn 1: the model calls run_calculator, which stops for approval. Returns the approval request.

    The store then serves turn 1, and the model plays later_turns on the following inference calls.
    """
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([[("run_calculator", _ASKED)]])
    first, _ = await _create(impl, input="What is 2+2?")
    request = next(item for item in first.output if item.type == "mcp_approval_request")
    assert (request.name, request.arguments, request.server_label) == ("run_calculator", _ASKED, "calc")
    stored = mock_responses_store.upsert_response_object.call_args.kwargs
    mock_responses_store.get_response_object.return_value = _OpenAIResponseObjectWithInputAndMessages(
        **first.model_dump(exclude={"input", "messages"}),
        input=[OpenAIResponseMessage(role="user", content="What is 2+2?")],
        messages=stored["messages"],
    )
    mock_inference_api.openai_chat_completion.reset_mock()
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(list(later_turns))
    return first, request


def _approval(request_id, approve=True, reason=None):
    return OpenAIResponseMCPApprovalResponse(approval_request_id=request_id, approve=approve, reason=reason)


def _mcp_calls(result):
    return [item for item in result.output if item.type == "mcp_call"]


def _tool_messages(call):
    return [m for m in call.args[0].messages if getattr(m, "role", None) == "tool"]


@pytest.mark.parametrize("stream", [False, True])
async def test_approved_call_runs_as_approved_before_inference(
    openai_responses_impl, mock_inference_api, mock_responses_store, calc_server, stream
):
    """The approved call runs with the approved arguments; the model is only asked to answer."""
    first, request = await _ask_for_approval(openai_responses_impl, mock_inference_api, mock_responses_store)
    assert calc_server.invoke.await_count == 0

    result, events = await _create(
        openai_responses_impl, stream=stream, input=[_approval(request.id)], previous_response_id=first.id
    )

    assert calc_server.invoke.await_count == 1
    assert calc_server.invoke.await_args.kwargs["tool_name"] == "run_calculator"
    assert calc_server.invoke.await_args.kwargs["kwargs"] == {"expression": "2+2"}
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 1
    sent = calls[0].args[0].messages
    assert sent[-2].tool_calls[0].function.name == "run_calculator"
    assert sent[-2].tool_calls[0].function.arguments == _ASKED
    assert (sent[-1].role, sent[-1].tool_call_id, sent[-1].content) == ("tool", sent[-2].tool_calls[0].id, "4")
    [call] = _mcp_calls(result)
    assert (call.name, call.arguments, call.output, call.error) == ("run_calculator", _ASKED, "4", None)
    assert call.approval_request_id == request.id
    assert [item.type for item in result.output] == ["mcp_list_tools", "mcp_call", "message"]
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER
    stored = mock_responses_store.upsert_response_object.call_args.kwargs
    assert _mcp_calls(stored["response_object"])[0].approval_request_id == request.id
    assert [m.role for m in stored["messages"][-3:]] == ["assistant", "tool", "assistant"]
    if stream:
        index = result.output.index(call)
        item_events = [
            (e.type, e.output_index, e.item.approval_request_id)
            for e in events
            if isinstance(getattr(e, "item", None), OpenAIResponseOutputMessageMCPCall)
        ]
        assert item_events == [
            ("response.output_item.added", index, request.id),
            ("response.output_item.done", index, request.id),
        ]


async def test_approval_covers_only_the_approved_call(
    openai_responses_impl, mock_inference_api, mock_responses_store, calc_server
):
    """A different call the model makes after the approved one asks for approval again; it is not run."""
    first, request = await _ask_for_approval(
        openai_responses_impl, mock_inference_api, mock_responses_store, later_turns=[[("run_calculator", _OTHER)]]
    )

    result, _ = await _create(openai_responses_impl, input=[_approval(request.id)], previous_response_id=first.id)

    assert calc_server.invoke.await_count == 1
    assert calc_server.invoke.await_args.kwargs["kwargs"] == {"expression": "2+2"}
    assert [call.arguments for call in _mcp_calls(result)] == [_ASKED]
    [asked_again] = [item for item in result.output if item.type == "mcp_approval_request"]
    assert asked_again.arguments == _OTHER
    assert asked_again.id != request.id


async def test_denied_call_is_not_run_and_the_model_is_told(
    openai_responses_impl, mock_inference_api, mock_responses_store, calc_server
):
    first, request = await _ask_for_approval(openai_responses_impl, mock_inference_api, mock_responses_store)

    result, _ = await _create(
        openai_responses_impl,
        input=[_approval(request.id, approve=False, reason="too costly")],
        previous_response_id=first.id,
    )

    assert calc_server.invoke.await_count == 0
    assert _mcp_calls(result) == []
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 1
    sent = calls[0].args[0].messages
    assert sent[-2].tool_calls[0].function.arguments == _ASKED
    assert sent[-1].tool_call_id == sent[-2].tool_calls[0].id
    assert "denied approval" in sent[-1].content
    assert "too costly" in sent[-1].content
    assert _answer_text(result) == _ANSWER


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("background", [False, True])
async def test_unknown_approval_request_id_is_a_400(
    openai_responses_impl, mock_inference_api, mock_responses_store, calc_server, stream, background
):
    if stream and background:
        pytest.skip("stream and background cannot be combined")
    first, _ = await _ask_for_approval(openai_responses_impl, mock_inference_api, mock_responses_store)

    # Raised by the call itself, before a stream or a background response exists.
    with pytest.raises(InvalidParameterError, match="No mcp_approval_request with this id") as exc_info:
        await openai_responses_impl.create_openai_response(
            CreateResponseRequest(
                model="gpt-4o",
                input=[_approval("approval_unknown")],
                previous_response_id=first.id,
                tools=[_calc_tool()],
                stream=stream,
                background=background,
            )
        )

    assert exc_info.value.status_code == 400
    assert calc_server.invoke.await_count == 0
    mock_inference_api.openai_chat_completion.assert_not_called()


async def test_approved_call_without_its_server_in_tools_is_a_400(
    openai_responses_impl, mock_inference_api, mock_responses_store, calc_server
):
    first, request = await _ask_for_approval(openai_responses_impl, mock_inference_api, mock_responses_store)

    with pytest.raises(InvalidParameterError, match="needs this MCP server in tools"):
        await _create(openai_responses_impl, input=[_approval(request.id)], previous_response_id=first.id, tools=[])

    assert calc_server.invoke.await_count == 0


async def test_approved_call_outside_allowed_tools_is_not_run(
    openai_responses_impl, mock_inference_api, mock_responses_store, calc_server
):
    """A server that no longer allows the tool does not run it; the model is told."""
    first, request = await _ask_for_approval(openai_responses_impl, mock_inference_api, mock_responses_store)
    mock_responses_store.get_response_object.return_value.output = [request]
    mock_responses_store.get_response_object.return_value.tools = None

    result, _ = await _create(
        openai_responses_impl,
        input=[_approval(request.id)],
        previous_response_id=first.id,
        tools=[_calc_tool(allowed_tools=["some_other_tool"])],
    )

    assert calc_server.invoke.await_count == 0
    assert _mcp_calls(result) == []
    [told] = _tool_messages(mock_inference_api.openai_chat_completion.call_args_list[0])
    assert "'run_calculator' is not available" in told.content


@pytest.mark.parametrize(
    ("kwargs", "skipped"),
    [
        ({"metadata": {"avey_tool_limits": "calc=1"}}, None),
        ({"max_tool_calls": 1}, "maximum tool calls limit (1)"),
    ],
    ids=["tool-limit", "max-tool-calls"],
)
async def test_approved_call_counts_once_toward_limits(
    openai_responses_impl, mock_inference_api, mock_responses_store, calc_server, kwargs, skipped
):
    """The approved call uses up a limit of one, so the tool is no longer offered to the model."""
    first, request = await _ask_for_approval(openai_responses_impl, mock_inference_api, mock_responses_store)

    result, _ = await _create(
        openai_responses_impl, input=[_approval(request.id)], previous_response_id=first.id, **kwargs
    )

    assert calc_server.invoke.await_count == 1
    assert len(_mcp_calls(result)) == 1
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 1
    assert calls[0].args[0].tools is None
    assert _answer_text(result) == _ANSWER


async def test_two_approvals_past_a_tool_limit_run_one_call(
    openai_responses_impl, mock_inference_api, mock_responses_store, calc_server
):
    """Approved calls obey the per-tool limit: the second is skipped and the limit is reported."""
    first, request = await _ask_for_approval(openai_responses_impl, mock_inference_api, mock_responses_store)
    second = OpenAIResponseMCPApprovalRequest(
        id="approval_second", name="run_calculator", arguments=_OTHER, server_label="calc"
    )
    mock_responses_store.get_response_object.return_value.output.append(second)

    result, _ = await _create(
        openai_responses_impl,
        input=[_approval(request.id), _approval(second.id)],
        previous_response_id=first.id,
        metadata={"avey_tool_limits": "calc=1"},
    )

    assert calc_server.invoke.await_count == 1
    assert [call.approval_request_id for call in _mcp_calls(result)] == [request.id]
    assert [(item.tool, item.limit) for item in result.output if item.type == "tool_limit_reached"] == [("calc", 1)]
    told = _tool_messages(mock_inference_api.openai_chat_completion.call_args_list[0])
    assert [("calc call limit (1)" in m.content) for m in told] == [False, True]


async def test_approval_in_replayed_input_is_acted_on_once(openai_responses_impl, mock_inference_api, calc_server):
    """Without previous_response_id the input carries the request; a response followed by its call is done."""
    request = OpenAIResponseMCPApprovalRequest(
        id="approval_1", name="run_calculator", arguments=_ASKED, server_label="calc"
    )
    turn = [OpenAIResponseMessage(role="user", content="What is 2+2?"), request, _approval(request.id)]
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])
    result, _ = await _create(openai_responses_impl, input=turn)
    assert calc_server.invoke.await_count == 1
    [call] = _mcp_calls(result)
    assert call.approval_request_id == request.id

    replay = [*turn, call, result.output[-1], OpenAIResponseMessage(role="user", content="And 3+3?")]
    result, _ = await _create(openai_responses_impl, input=replay)
    assert calc_server.invoke.await_count == 1
    assert _mcp_calls(result) == []
