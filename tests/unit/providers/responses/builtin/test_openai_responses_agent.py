# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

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

from ogx.providers.inline.responses.builtin.responses.streaming import (
    _MAX_TOOL_CALLS_FALLBACK_ANSWER,
    _MAX_TOOL_CALLS_REACHED_PROMPT,
    _MAX_TOOL_CALLS_RETRY_PROMPT,
)
from ogx_api import (
    ContextLengthExceededError,
    InternalServerError,
    OpenAISystemMessageParam,
    OpenAIUserMessageParam,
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
    from openai.types.completion_usage import CompletionUsage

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
    from openai.types.completion_usage import CompletionUsage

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
    from openai.types.completion_usage import CompletionUsage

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


@pytest.fixture
def web_search_tool(openai_responses_impl, mock_tool_runtime_api):
    # At this rev web_search runs through the tool runtime, not a web_search API.
    openai_responses_impl.tool_groups_api.get_tool.return_value = ToolDef(
        name="web_search", toolgroup_id="web_search", description="Search the web", input_schema={}
    )
    mock_tool_runtime_api.invoke_tool.return_value = ToolInvocationResult(content="Search results")
    return mock_tool_runtime_api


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


def _has_answer_prompt(messages):
    return any(getattr(m, "content", None) == _MAX_TOOL_CALLS_REACHED_PROMPT for m in messages)


async def test_max_tool_calls_asks_model_to_answer(
    openai_responses_impl, mock_inference_api, mock_responses_store, web_search_tool
):
    """The call that drops capped tools tells the model to answer; the prompt is not stored or returned."""
    mock_inference_api.openai_chat_completion.side_effect = _web_search_until_dropped_stream

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[OpenAIResponseInputToolWebSearch(type="web_search")],
            max_tool_calls=1,
            store=True,
            stream=False,
        )
    )

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 2
    assert not _has_answer_prompt(calls[0].args[0].messages)
    last_message = calls[1].args[0].messages[-1]
    assert isinstance(last_message, OpenAIUserMessageParam)
    assert last_message.content == _MAX_TOOL_CALLS_REACHED_PROMPT
    assert _MAX_TOOL_CALLS_REACHED_PROMPT not in result.model_dump_json()
    mock_responses_store.upsert_response_object.assert_awaited()
    for call in mock_responses_store.upsert_response_object.call_args_list:
        assert not _has_answer_prompt(call.kwargs["messages"])
        assert _MAX_TOOL_CALLS_REACHED_PROMPT not in call.kwargs["response_object"].model_dump_json()


async def test_max_tool_calls_answer_prompt_not_streamed(openai_responses_impl, mock_inference_api, web_search_tool):
    """The answer prompt never appears in streamed events."""
    mock_inference_api.openai_chat_completion.side_effect = _web_search_until_dropped_stream

    stream = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[OpenAIResponseInputToolWebSearch(type="web_search")],
            max_tool_calls=1,
            stream=True,
        )
    )
    events = [event async for event in stream]

    assert events[-1].type == "response.completed"
    assert _has_answer_prompt(mock_inference_api.openai_chat_completion.call_args_list[-1].args[0].messages)
    assert all(_MAX_TOOL_CALLS_REACHED_PROMPT not in event.model_dump_json() for event in events)


@pytest.mark.parametrize("max_tool_calls", [None, 2])
async def test_answer_prompt_absent_below_max_tool_calls(
    openai_responses_impl, mock_inference_api, web_search_tool, max_tool_calls
):
    """Calls that still offer the built-in tools carry no answer prompt."""
    n_calls = {"count": 0}

    def search_once(params):
        n_calls["count"] += 1
        if n_calls["count"] == 1:
            return _web_search_until_dropped_stream(params)
        return _call_until_dropped_stream(params, "never_offered")

    mock_inference_api.openai_chat_completion.side_effect = search_once

    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[OpenAIResponseInputToolWebSearch(type="web_search")],
            max_tool_calls=max_tool_calls,
            stream=False,
        )
    )

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 2
    assert _offered_tool_names(calls[1]) == ["web_search"]
    assert not any(_has_answer_prompt(call.args[0].messages) for call in calls)
    assert result.status == "completed"


_TOOL_CALL_TEXT = (
    "<tool_call>web_search\n<arg_key>query</arg_key>\n"
    "<arg_value>insulin glargine Lantus FDA safety label change 2025 2026</arg_value>\n</tool_call>"
)


def _search_then_answers(answers):
    """A model that searches while web_search is offered, then writes each of answers in turn."""
    calls = {"count": 0}

    def fake_inference(params):
        if "web_search" in {tool["function"]["name"] for tool in params.tools or []}:
            return _web_search_until_dropped_stream(params)
        text = answers[calls["count"]]
        calls["count"] += 1

        async def stream():
            for start in range(0, len(text), 5):
                yield ChatCompletionChunk(
                    id="test_123",
                    choices=[Choice(index=0, delta=ChoiceDelta(role="assistant", content=text[start : start + 5]))],
                    created=1234567890,
                    model="gpt-4o",
                    object="chat.completion.chunk",
                )
            yield ChatCompletionChunk(
                id="test_123",
                choices=[Choice(index=0, delta=ChoiceDelta(), finish_reason="stop")],
                created=1234567890,
                model="gpt-4o",
                object="chat.completion.chunk",
                usage=CompletionUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
            )

        return stream()

    return fake_inference


async def _create_capped(openai_responses_impl, stream, max_tool_calls=1):
    result = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[OpenAIResponseInputToolWebSearch(type="web_search")],
            max_tool_calls=max_tool_calls,
            store=True,
            stream=stream,
        )
    )
    if not stream:
        return result, [result]
    events = [event async for event in result]
    assert events[-1].type == "response.completed"
    return events[-1].response, events


def _streamed_text(events):
    return "".join(event.delta for event in events if getattr(event, "type", None) == "response.output_text.delta")


@pytest.mark.parametrize("stream", [False, True])
async def test_max_tool_calls_retries_tool_call_text(
    openai_responses_impl, mock_inference_api, mock_responses_store, web_search_tool, stream
):
    """A capped answer that opens with tool-call text is discarded and retried once; its tokens still count."""
    mock_inference_api.openai_chat_completion.side_effect = _search_then_answers(
        ["\n " + _TOOL_CALL_TEXT, "Here is the answer."]
    )

    response, events = await _create_capped(openai_responses_impl, stream)

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 3
    assert calls[2].args[0].tools is None
    assert calls[2].args[0].messages[-1].content == _MAX_TOOL_CALLS_RETRY_PROMPT
    assert response.output[-1].content[0].text == "Here is the answer."
    assert len([item for item in response.output if isinstance(item, OpenAIResponseMessage)]) == 1
    assert response.usage.input_tokens == 200
    assert response.usage.output_tokens == 20
    if stream:
        assert _streamed_text(events) == "Here is the answer."
    for item in [
        *events,
        *(c.kwargs["response_object"] for c in mock_responses_store.upsert_response_object.call_args_list),
    ]:
        assert "tool_call>" not in item.model_dump_json()
    for call in mock_responses_store.upsert_response_object.call_args_list:
        assert all("tool_call>" not in str(getattr(m, "content", "")) for m in call.kwargs["messages"])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("retry_text", "expected"),
    [
        (
            _TOOL_CALL_TEXT + "\n<tool_call>web_open\nurl=https://example.com</arg_value>",
            _MAX_TOOL_CALLS_FALLBACK_ANSWER,
        ),
        (
            _TOOL_CALL_TEXT + "\n\nThe Lantus label was last updated in 2025.",
            "The Lantus label was last updated in 2025.",
        ),
    ],
)
async def test_max_tool_calls_tool_call_text_twice(
    openai_responses_impl, mock_inference_api, web_search_tool, stream, retry_text, expected
):
    """When the retry also opens with tool-call text, only its plain text (or a fallback) reaches the client."""
    mock_inference_api.openai_chat_completion.side_effect = _search_then_answers(
        ["<|tool_call|>web_search", retry_text]
    )

    response, events = await _create_capped(openai_responses_impl, stream)

    assert len(mock_inference_api.openai_chat_completion.call_args_list) == 3
    assert response.output[-1].content[0].text == expected
    assert response.usage.output_tokens == 20
    if stream:
        assert _streamed_text(events) == expected
    assert all("<tool_call" not in e.model_dump_json() and "<|tool_call" not in e.model_dump_json() for e in events)


@pytest.mark.parametrize("stream", [False, True])
async def test_max_tool_calls_plain_answer_streams_unchanged(
    openai_responses_impl, mock_inference_api, web_search_tool, stream
):
    """A capped answer that is plain text, including one opening with '<', is streamed as is without a retry."""
    answer = "<b>Insulin</b> glargine: no 2025 label change was found."
    mock_inference_api.openai_chat_completion.side_effect = _search_then_answers([answer])

    response, events = await _create_capped(openai_responses_impl, stream)

    assert len(mock_inference_api.openai_chat_completion.call_args_list) == 2
    assert response.output[-1].content[0].text == answer
    if stream:
        deltas = [e.delta for e in events if getattr(e, "type", None) == "response.output_text.delta"]
        # Decided on the first chunk, so the text streams in the model's own pieces.
        assert deltas[0] == answer[:5]
        assert "".join(deltas) == answer


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("max_tool_calls", [None, 2])
async def test_tool_call_text_not_retried_below_max_tool_calls(
    openai_responses_impl, mock_inference_api, web_search_tool, stream, max_tool_calls
):
    """Calls that still offer the capped tools are neither held back nor retried."""
    n_calls = {"count": 0}
    answer_stream = _search_then_answers([_TOOL_CALL_TEXT])

    def search_once(params):
        n_calls["count"] += 1
        if n_calls["count"] == 1:
            return _web_search_until_dropped_stream(params)
        return answer_stream(params.model_copy(update={"tools": None}))

    mock_inference_api.openai_chat_completion.side_effect = search_once

    response, events = await _create_capped(openai_responses_impl, stream, max_tool_calls=max_tool_calls)

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 2
    assert _offered_tool_names(calls[1]) == ["web_search"]
    assert response.output[-1].content[0].text == _TOOL_CALL_TEXT
    if stream:
        assert _streamed_text(events) == _TOOL_CALL_TEXT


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
