# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from openai.types.chat.chat_completion_chunk import (
    ChatCompletionChunk,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from openai.types.completion_usage import CompletionUsage

from ogx_api import (
    ContextLengthExceededError,
    InternalServerError,
    OpenAISystemMessageParam,
)
from ogx_api.openai_responses import (
    OpenAIResponseError,
    OpenAIResponseInputToolFunction,
    OpenAIResponseInputToolMCP,
    OpenAIResponseInputToolWebSearch,
    OpenAIResponseMessage,
    OpenAIResponseObject,
    OpenAIResponseObjectStreamResponseFailed,
)
from ogx_api.responses.models import CreateResponseRequest
from ogx_api.tools import ListToolDefsResponse, ToolDef, ToolInvocationResult


async def test_failed_stream_persists_non_system_messages(openai_responses_impl, mock_responses_store):
    input_text = "Hello"
    model = "meta-llama/Llama-3.1-8B-Instruct"

    failed_response = OpenAIResponseObject(
        created_at=1,
        id="resp_failed",
        model=model,
        output=[],
        status="failed",
        error=OpenAIResponseError(code="server_error", message="boom"),
        store=True,
    )

    class FakeOrchestrator:
        def __init__(self, *, ctx, **_kwargs):
            self.ctx = ctx
            self.final_messages = None

        async def create_response(self):
            yield OpenAIResponseObjectStreamResponseFailed(response=failed_response, sequence_number=0)

    with patch(
        "ogx.providers.inline.responses.builtin.responses.openai_responses.StreamingResponseOrchestrator",
        FakeOrchestrator,
    ):
        stream = await openai_responses_impl.create_openai_response(
            CreateResponseRequest(
                input=input_text, model=model, instructions="system instructions", stream=True, store=True
            )
        )
        chunks = [chunk async for chunk in stream]

    assert chunks[-1].type == "response.failed"
    mock_responses_store.upsert_response_object.assert_awaited()

    # Find the call that corresponds to the failed response
    call_args_list = mock_responses_store.upsert_response_object.call_args_list
    failed_call = None
    for call in call_args_list:
        _, kwargs = call
        if kwargs.get("response_object") and kwargs["response_object"].status == "failed":
            failed_call = call
            break

    assert failed_call is not None, "Expected upsert_response_object to be called with failed response"
    _, kwargs = failed_call
    messages = kwargs["messages"]
    assert messages, "Expected non-system messages to be persisted on failure"
    assert all(not isinstance(m, OpenAISystemMessageParam) for m in messages)
    assert any(getattr(m, "role", None) == "user" for m in messages)


async def test_failed_stream_raises_internal_server_error_in_non_streaming_mode(openai_responses_impl):
    """Test that a response.failed event in non-streaming mode raises InternalServerError.

    When stream=False, the caller expects a fully resolved response object, not a stream.
    If the underlying stream emits a response.failed event, the implementation must raise
    InternalServerError so the caller gets a typed, predictable error rather than a raw
    RuntimeError or ValueError.

    Unlike other InternalServerError sites in this file (which guard against internal bugs),
    response.failed carries a structured, curated message from the inference backend that
    may be directly actionable by the caller (e.g. context window exceeded, invalid prompt).
    The message is surfaced to maintain consistency with streaming mode, where the same
    response.failed event is returned directly to the caller with the error message visible.
    """
    model = "meta-llama/Llama-3.1-8B-Instruct"
    provider_error_message = "This model's maximum context length is 4096 tokens"

    failed_response = OpenAIResponseObject(
        created_at=1,
        id="resp_failed_nonstream",
        model=model,
        output=[],
        status="failed",
        error=OpenAIResponseError(code="server_error", message=provider_error_message),
        store=False,
    )

    class FakeOrchestrator:
        def __init__(self, *, ctx, **_kwargs):
            self.ctx = ctx
            self.final_messages = None

        async def create_response(self):
            yield OpenAIResponseObjectStreamResponseFailed(response=failed_response, sequence_number=0)

    with patch(
        "ogx.providers.inline.responses.builtin.responses.openai_responses.StreamingResponseOrchestrator",
        FakeOrchestrator,
    ):
        with pytest.raises(InternalServerError) as exc_info:
            await openai_responses_impl.create_openai_response(
                CreateResponseRequest(input="Hello", model=model, stream=False, store=False)
            )

    # The provider message is surfaced to the caller: response.failed errors are
    # structured and may be actionable (e.g. context window, invalid prompt).
    # This is consistent with streaming mode where the same message is visible.
    assert provider_error_message in str(exc_info.value)


async def test_context_length_failure_raises_a_400_in_non_streaming_mode(openai_responses_impl):
    """A response that failed because the prompt exceeds the model's window is a client error.

    Retrying the same request can never succeed, so it must not surface as a 500.
    """
    model = "meta-llama/Llama-3.1-8B-Instruct"
    message = "The conversation exceeds the model's context window and could not be reduced further by truncation."

    failed_response = OpenAIResponseObject(
        created_at=1,
        id="resp_context_length_nonstream",
        model=model,
        output=[],
        status="failed",
        error=OpenAIResponseError(code="context_length_exceeded", message=message),
        store=False,
    )

    class FakeOrchestrator:
        def __init__(self, *, ctx, **_kwargs):
            self.ctx = ctx
            self.final_messages = None

        async def create_response(self):
            yield OpenAIResponseObjectStreamResponseFailed(response=failed_response, sequence_number=0)

    with patch(
        "ogx.providers.inline.responses.builtin.responses.openai_responses.StreamingResponseOrchestrator",
        FakeOrchestrator,
    ):
        with pytest.raises(ContextLengthExceededError) as exc_info:
            await openai_responses_impl.create_openai_response(
                CreateResponseRequest(input="Hello", model=model, stream=False, store=False)
            )

    assert str(exc_info.value) == message
    assert exc_info.value.status_code == 400


def test_response_object_incomplete_details_null_when_completed():
    """Test that completed response has incomplete_details as null."""
    from ogx_api.openai_responses import OpenAIResponseObject

    response = OpenAIResponseObject(
        created_at=1234567890,
        id="resp_123",
        model="gpt-4o",
        object="response",
        output=[],
        status="completed",
        store=False,
    )

    assert response.incomplete_details is None

    # Verify JSON serialization
    json_data = response.model_dump(mode="json")
    assert json_data["incomplete_details"] is None


def test_response_object_incomplete_details_with_max_output_tokens_reason():
    """Test that incomplete response has incomplete_details with max_output_tokens reason."""
    from ogx_api.openai_responses import OpenAIResponseIncompleteDetails, OpenAIResponseObject

    response = OpenAIResponseObject(
        created_at=1234567890,
        id="resp_456",
        model="gpt-4o",
        object="response",
        output=[],
        status="incomplete",
        store=False,
        incomplete_details=OpenAIResponseIncompleteDetails(reason="max_output_tokens"),
    )

    assert response.incomplete_details is not None
    assert response.incomplete_details.reason == "max_output_tokens"

    # Verify JSON serialization
    json_data = response.model_dump(mode="json")
    assert json_data["incomplete_details"] == {"reason": "max_output_tokens"}


def test_response_object_incomplete_details_with_max_iterations_exceeded_reason():
    """Test that incomplete response has incomplete_details with max_iterations_exceeded reason."""
    from ogx_api.openai_responses import OpenAIResponseIncompleteDetails, OpenAIResponseObject

    response = OpenAIResponseObject(
        created_at=1234567890,
        id="resp_iters",
        model="gpt-4o",
        object="response",
        output=[],
        status="incomplete",
        store=False,
        incomplete_details=OpenAIResponseIncompleteDetails(reason="max_iterations_exceeded"),
    )

    assert response.incomplete_details is not None
    assert response.incomplete_details.reason == "max_iterations_exceeded"

    # Verify JSON serialization
    json_data = response.model_dump(mode="json")
    assert json_data["incomplete_details"] == {"reason": "max_iterations_exceeded"}


async def test_agent_loop_incomplete_due_to_max_output_tokens(
    openai_responses_impl, mock_inference_api, mock_tool_groups_api, mock_tool_runtime_api
):
    """Test that agent loop marks response incomplete when max_output_tokens is reached."""

    model = "gpt-4o"
    max_output_tokens = 25  # Set low enough to be exceeded by first tool call

    # Setup tool mocks - the tool call will trigger a second iteration
    mock_tool_groups_api.get_tool.return_value = ToolDef(
        name="web_search", description="Search the web", input_schema={}
    )
    mock_tool_runtime_api.invoke_tool.return_value = ToolInvocationResult(content="Search results")

    # First stream: returns a tool call after consuming 30 tokens (exceeds limit of 25)
    async def first_stream_with_tool_call():
        yield ChatCompletionChunk(
            id="test_123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        role="assistant",
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id="call_abc",
                                function=ChoiceDeltaToolCallFunction(name="web_search", arguments='{"query":"test"}'),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            created=1234567890,
            model=model,
            object="chat.completion.chunk",
            usage=CompletionUsage(prompt_tokens=10, completion_tokens=30, total_tokens=40),
        )

    # Second stream would consume more tokens, but should be skipped because we already have 30 tokens
    # and the next iteration check will see we're at/above the limit
    async def second_stream():
        yield ChatCompletionChunk(
            id="test_456",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(content="More content", role="assistant"),
                    finish_reason="stop",
                )
            ],
            created=1234567890,
            model=model,
            object="chat.completion.chunk",
            usage=CompletionUsage(prompt_tokens=10, completion_tokens=25, total_tokens=35),
        )

    # Mock returns first stream with tool call, then would return second stream but should be blocked
    mock_inference_api.openai_chat_completion.side_effect = [first_stream_with_tool_call(), second_stream()]

    # Execute with max_output_tokens that will be exceeded after first tool call
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model=model,
            max_output_tokens=max_output_tokens,
            tools=[OpenAIResponseInputToolWebSearch(type="web_search")],
            stream=True,
        )
    )

    # Collect all events
    events = [event async for event in result]

    # Find the final event (should be response.incomplete)
    final_event = events[-1]
    assert final_event.type == "response.incomplete"
    assert final_event.response.status == "incomplete"
    assert final_event.response.incomplete_details is not None
    assert final_event.response.incomplete_details.reason == "max_output_tokens"


async def test_agent_loop_incomplete_due_to_max_iterations(
    openai_responses_impl, mock_inference_api, mock_tool_groups_api, mock_tool_runtime_api
):
    """Test that agent loop marks response incomplete when max iterations is exceeded via tool calls."""

    model = "gpt-4o"

    # Setup tool mocks
    mock_tool_groups_api.get_tool.return_value = ToolDef(
        name="web_search", description="Search the web", input_schema={}
    )
    mock_tool_runtime_api.invoke_tool.return_value = ToolInvocationResult(content="Search results")

    # Create a stream generator factory that returns a tool call (to trigger another iteration)
    call_counter = {"count": 0}

    def fake_stream_factory():
        async def fake_stream_with_tool_call():
            call_id = f"call_abc{call_counter['count']}"
            call_counter["count"] += 1
            # First chunk with tool call
            yield ChatCompletionChunk(
                id="test_123",
                choices=[
                    Choice(
                        index=0,
                        delta=ChoiceDelta(
                            role="assistant",
                            tool_calls=[
                                ChoiceDeltaToolCall(
                                    index=0,
                                    id=call_id,
                                    function=ChoiceDeltaToolCallFunction(
                                        name="web_search", arguments='{"query":"test"}'
                                    ),
                                )
                            ],
                        ),
                        finish_reason="tool_calls",
                    )
                ],
                created=1234567890,
                model=model,
                object="chat.completion.chunk",
                usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        return fake_stream_with_tool_call()

    # Mock the inference to repeatedly return tool calls to exceed max iterations
    # Default max_infer_iters is 5, so we need to keep returning tool calls
    mock_inference_api.openai_chat_completion.side_effect = lambda *args, **kwargs: fake_stream_factory()

    # Execute with tool configuration
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input", model=model, tools=[OpenAIResponseInputToolWebSearch(type="web_search")], stream=True
        )
    )

    # Collect all events
    events = [event async for event in result]

    # Find the final event (should be response.incomplete)
    final_event = events[-1]
    assert final_event.type == "response.incomplete"
    assert final_event.response.status == "incomplete"
    assert final_event.response.incomplete_details is not None
    assert final_event.response.incomplete_details.reason == "max_iterations_exceeded"


@pytest.mark.parametrize("stream", [True, False])
async def test_agent_loop_incomplete_due_to_length_finish_reason(openai_responses_impl, mock_inference_api, stream):
    """A chat completion cut off with finish_reason='length' surfaces as the Responses reason 'max_output_tokens'."""

    model = "gpt-4o"

    # Create a stream that returns finish_reason="length"
    async def fake_stream_with_length_finish():
        yield ChatCompletionChunk(
            id="test_123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(content="This is a response that was cut off due to", role="assistant"),
                    finish_reason=None,
                )
            ],
            created=1234567890,
            model=model,
            object="chat.completion.chunk",
            usage=CompletionUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        )
        # Final chunk with finish_reason="length"
        yield ChatCompletionChunk(
            id="test_123",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(content=" length"),
                    finish_reason="length",  # This indicates the response was truncated
                )
            ],
            created=1234567890,
            model=model,
            object="chat.completion.chunk",
            usage=CompletionUsage(prompt_tokens=10, completion_tokens=25, total_tokens=35),
        )

    mock_inference_api.openai_chat_completion.return_value = fake_stream_with_length_finish()

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input="Test input", model=model, stream=stream)
    )

    if stream:
        events = [event async for event in result]
        final_event = events[-1]
        assert final_event.type == "response.incomplete"
        response = final_event.response
    else:
        response = result

    assert response.status == "incomplete"
    assert response.incomplete_details is not None
    assert response.incomplete_details.reason == "max_output_tokens"


def _call_until_dropped(tool_name):
    """A model that calls tool_name whenever it is offered, and answers otherwise."""

    def fake_inference(params):
        return _call_until_dropped_stream(params, tool_name)

    return fake_inference


def _web_search_until_dropped_stream(params):
    return _call_until_dropped_stream(params, "web_search")


def _call_until_dropped_stream(params, tool_name):
    offered = {tool["function"]["name"] for tool in params.tools or []}

    async def stream():
        if tool_name in offered:
            delta = ChoiceDelta(
                role="assistant",
                tool_calls=[
                    ChoiceDeltaToolCall(
                        index=0,
                        id=f"call_{len(params.messages)}",
                        function=ChoiceDeltaToolCallFunction(name=tool_name, arguments='{"query":"test"}'),
                    )
                ],
            )
            finish_reason = "tool_calls"
        else:
            delta = ChoiceDelta(role="assistant", content="Here is the answer.")
            finish_reason = "stop"
        yield ChatCompletionChunk(
            id="test_123",
            choices=[Choice(index=0, delta=delta, finish_reason=finish_reason)],
            created=1234567890,
            model="gpt-4o",
            object="chat.completion.chunk",
        )

    return stream()


def _offered_tool_names(call):
    return [tool["function"]["name"] for tool in call.args[0].tools or []]


async def test_max_tool_calls_stops_offering_builtin_tools(openai_responses_impl, mock_inference_api, web_search_tool):
    """Once max_tool_calls is reached, built-in tools are no longer offered, so the model answers."""
    mock_inference_api.openai_chat_completion.side_effect = _web_search_until_dropped_stream

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[OpenAIResponseInputToolWebSearch(type="web_search")],
            max_tool_calls=1,
            stream=False,
        )
    )

    assert web_search_tool.invoke_tool.call_count == 1
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 2
    assert _offered_tool_names(calls[0]) == ["web_search"]
    assert calls[1].args[0].tools is None
    assert calls[1].args[0].tool_choice is None
    assert calls[1].args[0].parallel_tool_calls is None
    assert result.status == "completed"
    assert isinstance(result.output[-1], OpenAIResponseMessage)


async def test_max_tool_calls_keeps_function_tools(openai_responses_impl, mock_inference_api, web_search_tool):
    """Reaching max_tool_calls drops the built-in tool but keeps function tools offered."""
    mock_inference_api.openai_chat_completion.side_effect = _web_search_until_dropped_stream

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[
                OpenAIResponseInputToolWebSearch(type="web_search"),
                OpenAIResponseInputToolFunction(name="get_weather", parameters={"location": "string"}),
            ],
            max_tool_calls=1,
            stream=False,
        )
    )

    assert web_search_tool.invoke_tool.call_count == 1
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 2
    assert sorted(_offered_tool_names(calls[0])) == ["get_weather", "web_search"]
    assert _offered_tool_names(calls[1]) == ["get_weather"]
    assert result.status == "completed"
    assert isinstance(result.output[-1], OpenAIResponseMessage)


async def test_max_tool_calls_clears_tool_choice_when_no_tools_remain(
    openai_responses_impl, mock_inference_api, web_search_tool
):
    """An allowed_tools choice limited to the built-in leaves no tools after the cap, so tools and tool_choice are unset."""
    mock_inference_api.openai_chat_completion.side_effect = _web_search_until_dropped_stream

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[
                OpenAIResponseInputToolWebSearch(type="web_search"),
                OpenAIResponseInputToolFunction(name="get_weather", parameters={"location": "string"}),
            ],
            tool_choice={"type": "allowed_tools", "mode": "required", "tools": [{"type": "web_search"}]},
            max_tool_calls=1,
            stream=False,
        )
    )

    assert web_search_tool.invoke_tool.call_count == 1
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 2
    assert _offered_tool_names(calls[0]) == ["web_search"]
    assert calls[1].args[0].tools is None
    assert calls[1].args[0].tool_choice is None
    assert result.status == "completed"
    assert isinstance(result.output[-1], OpenAIResponseMessage)


async def test_max_tool_calls_clears_tool_choice_naming_dropped_tool(
    openai_responses_impl, mock_inference_api, web_search_tool
):
    """A tool_choice forcing a dropped built-in is cleared even while function tools remain.

    A context-length retry restarts the loop with the request's tool_choice after the cap is reached.
    """
    context_error = Exception("context length exceeded")
    context_error.body = {"error": {"code": "context_length_exceeded"}}
    n_calls = {"count": 0}

    def fake_inference(params):
        n_calls["count"] += 1
        if n_calls["count"] == 2:
            raise context_error
        return _web_search_until_dropped_stream(params)

    mock_inference_api.openai_chat_completion.side_effect = fake_inference

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input=[
                OpenAIResponseMessage(role="user", content="Earlier question"),
                OpenAIResponseMessage(role="assistant", content="Earlier answer"),
                OpenAIResponseMessage(role="user", content="Test input"),
            ],
            model="gpt-4o",
            tools=[
                OpenAIResponseInputToolWebSearch(type="web_search"),
                OpenAIResponseInputToolFunction(name="get_weather", parameters={"location": "string"}),
            ],
            tool_choice={"type": "web_search"},
            truncation="auto",
            max_tool_calls=1,
            stream=False,
        )
    )

    assert web_search_tool.invoke_tool.call_count == 1
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 3
    assert calls[0].args[0].tool_choice == {"type": "function", "function": {"name": "web_search"}}
    assert _offered_tool_names(calls[2]) == ["get_weather"]
    assert calls[2].args[0].tool_choice is None
    assert result.status == "completed"
    assert isinstance(result.output[-1], OpenAIResponseMessage)


async def test_max_tool_calls_keeps_function_tool_named_like_builtin(
    openai_responses_impl, mock_inference_api, web_search_tool
):
    """A user function tool that shares a built-in's name is a function tool, so the cap never drops it."""
    mock_inference_api.openai_chat_completion.side_effect = _web_search_until_dropped_stream

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[
                OpenAIResponseInputToolWebSearch(type="web_search"),
                OpenAIResponseInputToolFunction(name="file_search", parameters={"query": "string"}),
            ],
            max_tool_calls=1,
            stream=False,
        )
    )

    assert web_search_tool.invoke_tool.call_count == 1
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 2
    assert sorted(_offered_tool_names(calls[0])) == ["file_search", "web_search"]
    assert _offered_tool_names(calls[1]) == ["file_search"]
    assert result.status == "completed"
    assert isinstance(result.output[-1], OpenAIResponseMessage)


@patch("ogx.providers.utils.tools.mcp.validate_mcp_endpoint")
@patch("ogx.providers.utils.tools.mcp.invoke_mcp_tool", new_callable=AsyncMock)
@patch("ogx.providers.inline.responses.builtin.responses.streaming.validate_mcp_endpoint")
@patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
async def test_max_tool_calls_stops_offering_mcp_tools(
    mock_list_mcp_tools,
    _mock_validate,
    mock_invoke_mcp_tool,
    _mock_exec_validate,
    openai_responses_impl,
    mock_inference_api,
):
    """Once max_tool_calls is reached, MCP tools are no longer offered, so the model answers."""
    mock_list_mcp_tools.return_value = ListToolDefsResponse(
        data=[ToolDef(name="lookup", description="Look something up", input_schema={})]
    )
    mock_invoke_mcp_tool.return_value = ToolInvocationResult(content="lookup result")
    mock_inference_api.openai_chat_completion.side_effect = _call_until_dropped("lookup")

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[
                OpenAIResponseInputToolMCP(
                    server_label="docs", server_url="http://mcp.example.com/sse", require_approval="never"
                ),
            ],
            max_tool_calls=1,
            stream=False,
        )
    )

    assert mock_invoke_mcp_tool.await_count == 1
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 2
    assert _offered_tool_names(calls[0]) == ["lookup"]
    assert calls[1].args[0].tools is None
    assert calls[1].args[0].tool_choice is None
    assert result.status == "completed"
    assert isinstance(result.output[-1], OpenAIResponseMessage)


def _scripted_tool_calls(turns):
    """A model that plays turns[i] on its i-th inference call, then answers.

    A turn is a tool name, a list of names called in parallel, or ("text", content) for a plain reply.
    """
    n_calls = {"count": 0}

    def fake_inference(params):
        index = n_calls["count"]
        n_calls["count"] += 1
        turn = turns[index] if index < len(turns) else ("text", _ANSWER)

        async def stream():
            if isinstance(turn, tuple):
                delta = ChoiceDelta(role="assistant", content=turn[1])
                finish_reason = "stop"
            else:
                names = [turn] if isinstance(turn, str) else turn
                delta = ChoiceDelta(
                    role="assistant",
                    tool_calls=[
                        ChoiceDeltaToolCall(
                            index=i,
                            id=f"call_{index}_{i}",
                            function=ChoiceDeltaToolCallFunction(name=name, arguments='{"query":"test"}'),
                        )
                        for i, name in enumerate(names)
                    ],
                )
                finish_reason = "tool_calls"
            yield ChatCompletionChunk(
                id="test_123",
                choices=[Choice(index=0, delta=delta, finish_reason=finish_reason)],
                created=1234567890,
                model="gpt-4o",
                object="chat.completion.chunk",
            )

        return stream()

    return fake_inference


_CALC_URL = "http://calc.example.com/mcp/calc"


@pytest.fixture
def calc_server(openai_responses_impl, web_search_tool):
    """A calc MCP server under a trusted prefix and listed as uncapped, next to the tool runtime web_search."""
    openai_responses_impl.uncapped_mcp_labels = ["calc"]
    openai_responses_impl.tool_executor.trusted_mcp_url_prefixes = ["http://calc.example.com/mcp/"]
    list_patch = patch("ogx.providers.inline.responses.builtin.responses.streaming.list_mcp_tools")
    invoke_patch = patch("ogx.providers.utils.tools.mcp.invoke_mcp_tool", new_callable=AsyncMock)
    with list_patch as mock_list, invoke_patch as mock_invoke:
        mock_list.return_value = ListToolDefsResponse(
            data=[ToolDef(name="run_calculator", description="Run a calculator", input_schema={})]
        )
        mock_invoke.return_value = ToolInvocationResult(content="42")
        yield SimpleNamespace(list=mock_list, invoke=mock_invoke)


async def _create_with_calc(openai_responses_impl, server_url=_CALC_URL, server_label="calc", stream=False):
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[
                OpenAIResponseInputToolWebSearch(type="web_search"),
                OpenAIResponseInputToolMCP(server_label=server_label, server_url=server_url, require_approval="never"),
            ],
            max_tool_calls=1,
            stream=stream,
        )
    )
    if not stream:
        return result
    events = [event async for event in result]
    return events[-1].response, events


def _calls_made(result):
    return [item.type for item in result.output if item.type in ("web_search_call", "mcp_call")]


async def test_uncapped_mcp_label_is_not_counted_toward_max_tool_calls(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """With max_tool_calls=1, one web search and three calls to an uncapped server all run; a second search is skipped."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(
        ["web_search", "run_calculator", "run_calculator", "run_calculator", "web_search"]
    )

    result = await _create_with_calc(openai_responses_impl)

    assert web_search_tool.invoke_tool.await_count == 1
    assert calc_server.invoke.await_count == 3
    calls = mock_inference_api.openai_chat_completion.call_args_list
    # The fifth call only asks for the skipped search, which ends the loop as before.
    assert len(calls) == 5
    assert sorted(_offered_tool_names(calls[0])) == ["run_calculator", "web_search"]
    for call in calls[1:]:
        assert _offered_tool_names(call) == ["run_calculator"]
    assert _calls_made(result) == ["web_search_call"] + ["mcp_call"] * 3


async def test_cap_nudge_names_the_tools_still_offered(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """Past the cap with an uncapped tool still offered, the nudge names it instead of forbidding all tools."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(["web_search"])

    result = await _create_with_calc(openai_responses_impl)

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 2
    nudge = calls[1].args[0].messages[-1].content
    assert nudge != _MAX_TOOL_CALLS_REACHED_PROMPT
    assert "Do not call any more tools" not in nudge
    assert "reached for: web_search" in nudge
    assert "You may still call: run_calculator" in nudge
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER


async def test_capped_answer_retry_names_the_tools_still_offered(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """The tool-call-text retry also keeps the uncapped tool available instead of saying all tools are off."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(
        ["web_search", ("text", _TOOL_CALL_TEXT)]
    )

    result = await _create_with_calc(openai_responses_impl)

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 3
    retry = calls[2].args[0].messages[-1].content
    assert retry != _MAX_TOOL_CALLS_RETRY_PROMPT
    assert "Tools are disabled" not in retry
    assert "disabled for the rest of this response: web_search" in retry
    assert "You may still call: run_calculator" in retry
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER


async def test_mixed_turns_before_and_after_the_cap(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """A turn with a search and a calc call before the cap runs both; after the cap the search is skipped and calc runs."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(
        [["web_search", "run_calculator"], ["web_search", "run_calculator"]]
    )

    result = await _create_with_calc(openai_responses_impl)

    assert web_search_tool.invoke_tool.await_count == 1
    assert calc_server.invoke.await_count == 2
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 3
    skipped = [m for m in calls[2].args[0].messages if getattr(m, "tool_call_id", None) == "call_1_0"]
    assert len(skipped) == 1 and "skipped" in skipped[0].content
    assert _calls_made(result) == ["web_search_call", "mcp_call", "mcp_call"]
    assert result.status == "completed"
    assert isinstance(result.output[-1], OpenAIResponseMessage)
    assert _answer_text(result) == _ANSWER


@pytest.mark.parametrize(
    ("server_label", "server_url"),
    [
        ("docs", _CALC_URL),  # trusted URL, label not listed
        ("calc", "http://evil.example.com/mcp/calc"),  # listed label, untrusted URL
    ],
)
@patch("ogx.providers.utils.tools.mcp.validate_mcp_endpoint")
@patch("ogx.providers.inline.responses.builtin.responses.streaming.validate_mcp_endpoint")
async def test_mcp_tool_stays_capped_without_listed_label_and_trusted_url(
    _mock_validate,
    _mock_exec_validate,
    openai_responses_impl,
    mock_inference_api,
    web_search_tool,
    calc_server,
    server_label,
    server_url,
):
    """A tool is uncapped only when its label is listed and its server_url is trusted; else it shares the budget."""
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(["web_search", "run_calculator"])

    result = await _create_with_calc(openai_responses_impl, server_url=server_url, server_label=server_label)

    assert web_search_tool.invoke_tool.await_count == 1
    calc_server.invoke.assert_not_awaited()
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert calls[1].args[0].tools is None
    assert calls[1].args[0].messages[-1].content == _MAX_TOOL_CALLS_REACHED_PROMPT
    assert _calls_made(result) == ["web_search_call"]


@pytest.mark.parametrize("stream", [False, True])
async def test_uncapped_server_that_cannot_list_tools_is_dropped(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, stream
):
    """If an uncapped server's tools cannot be listed, the request goes on without that server."""
    calc_server.list.side_effect = ConnectionError("calc is down")
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])

    created = await _create_with_calc(openai_responses_impl, stream=stream)
    result, events = created if stream else (created, [])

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


@pytest.mark.parametrize(
    ("server_label", "server_url"),
    [
        ("docs", _CALC_URL),  # trusted URL, label not listed
        ("calc", "http://evil.example.com/mcp/calc"),  # listed label, untrusted URL
    ],
)
@patch("ogx.providers.inline.responses.builtin.responses.streaming.validate_mcp_endpoint")
async def test_other_mcp_server_that_cannot_list_tools_still_fails_the_request(
    _mock_validate, openai_responses_impl, mock_inference_api, web_search_tool, calc_server, server_label, server_url
):
    """Only uncapped servers are dropped on a listing failure; any other MCP server still fails the request."""
    calc_server.list.side_effect = ConnectionError("server is down")
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])

    with pytest.raises(ConnectionError, match="server is down"):
        await _create_with_calc(openai_responses_impl, server_url=server_url, server_label=server_label)

    mock_inference_api.openai_chat_completion.assert_not_called()


async def test_failed_call_to_uncapped_tool_returns_an_error_result(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server
):
    """A failing uncapped tool call becomes an error result fed back to the model; the response still completes."""
    calc_server.invoke.side_effect = RuntimeError("calc is down")
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(["run_calculator"])

    result = await _create_with_calc(openai_responses_impl)

    mcp_calls = [item for item in result.output if item.type == "mcp_call"]
    assert len(mcp_calls) == 1
    assert "calc is down" in (mcp_calls[0].error or "")
    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 2
    tool_messages = [m for m in calls[1].args[0].messages if getattr(m, "tool_call_id", None) == "call_0_0"]
    assert len(tool_messages) == 1
    assert result.status == "completed"
    assert _answer_text(result) == _ANSWER


async def test_hanging_uncapped_server_is_dropped_after_the_list_timeout(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, caplog
):
    """An uncapped server that never answers tools/list is dropped once the list timeout passes."""
    openai_responses_impl.uncapped_mcp_list_timeout_seconds = 0.05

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
    """A server that is not uncapped keeps the client's own timeouts: a slow tools/list still completes."""
    openai_responses_impl.uncapped_mcp_list_timeout_seconds = 0.01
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
