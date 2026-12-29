# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Per-response metrics and the summary line: counts only, labelled by model, server and outcome."""

import asyncio
from unittest.mock import patch

import pytest
from openai.types.chat.chat_completion_chunk import (
    ChatCompletionChunk,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import StatusCode

from ogx.providers.inline.responses.builtin.responses import streaming
from ogx_api.common.errors import ModelNotFoundError
from ogx_api.openai_responses import OpenAIResponseInputToolMCP, OpenAIResponseInputToolWebSearch
from ogx_api.responses.models import CreateResponseRequest
from ogx_api.tools import ToolInvocationResult
from tests.unit.providers.responses.builtin.test_openai_responses_agent_capped import _scripted_tool_calls
from tests.unit.providers.responses.builtin.test_openai_responses_tool_limits import _create_with_calc

_MARKER = "private-marker-7f3a"
_SUMMARY_LOGGER = "ogx.responses.summary"


@pytest.fixture
def recorded():
    with (
        patch.object(streaming.turns_per_response, "record") as turns,
        patch.object(streaming.tool_calls_per_response, "record") as tool_calls,
        patch.object(streaming.turn_limit_total, "add") as turn_limit,
        patch.object(streaming.mcp_list_tools_duration, "record") as list_duration,
    ):
        yield turns, tool_calls, turn_limit, list_duration


def _summaries(caplog) -> list[dict]:
    records = [r for r in caplog.records if r.name == _SUMMARY_LOGGER]
    assert all(isinstance(r.msg, dict) for r in records)
    return [r.msg for r in records]


def _calls_with_marker(n_calls: int):
    """A model that calls run_calculator n_calls times with the marker in its arguments, then answers."""
    count = {"n": 0}

    def fake_inference(params):
        index = count["n"]
        count["n"] += 1

        async def stream():
            if index < n_calls:
                delta = ChoiceDelta(
                    role="assistant",
                    tool_calls=[
                        ChoiceDeltaToolCall(
                            index=0,
                            id=f"call_{index}",
                            function=ChoiceDeltaToolCallFunction(
                                name="run_calculator", arguments=f'{{"expression": "{_MARKER}"}}'
                            ),
                        )
                    ],
                )
                finish_reason = "tool_calls"
            else:
                delta, finish_reason = ChoiceDelta(role="assistant", content="Done."), "stop"
            yield ChatCompletionChunk(
                id="c",
                choices=[Choice(index=0, delta=delta, finish_reason=finish_reason)],
                created=1,
                model="gpt-4o",
                object="chat.completion.chunk",
            )

        return stream()

    return fake_inference


@pytest.mark.parametrize("stream", [False, True])
async def test_counts_turns_and_tool_calls(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, recorded, caplog, stream
):
    turns, tool_calls, turn_limit, list_duration = recorded
    calc_server.invoke.return_value = ToolInvocationResult(content=f"result {_MARKER}")
    mock_inference_api.openai_chat_completion.side_effect = _calls_with_marker(2)

    with caplog.at_level("INFO", logger=_SUMMARY_LOGGER):
        created = await _create_with_calc(openai_responses_impl, stream=stream)
    result = created[0] if stream else created

    assert result.status == "completed"
    assert calc_server.invoke.await_count == 2
    turns.assert_called_once_with(3, {"model": "gpt-4o", "outcome": "completed"})
    tool_calls.assert_called_once_with(2, {"model": "gpt-4o", "outcome": "completed"})
    turn_limit.assert_not_called()
    (duration_call,) = list_duration.call_args_list
    assert duration_call.args[1] == {"server": "calc", "outcome": "ok"}
    (summary,) = _summaries(caplog)
    assert {k: summary[k] for k in ("turn_count", "tool_call_count", "turn_limit_reached", "outcome")} == {
        "turn_count": 3,
        "tool_call_count": 2,
        "turn_limit_reached": False,
        "outcome": "completed",
    }
    assert summary["finish_reason"] == "stop"
    # The marker is in both the tool arguments and the tool result; neither may reach the line.
    assert _MARKER not in str(summary) and "Test input" not in str(summary)


async def test_calls_skipped_by_a_tool_limit_are_not_counted(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, recorded
):
    _, tool_calls, _, _ = recorded
    mock_inference_api.openai_chat_completion.side_effect = _calls_with_marker(3)

    result = await _create_with_calc(openai_responses_impl, metadata={"avey_tool_limits": "calc=1"})

    assert result.status == "completed"
    assert calc_server.invoke.await_count == 1
    # tool_calls counts calls that ran; a skipped one never reaches the executor.
    tool_calls.assert_called_once_with(1, {"model": "gpt-4o", "outcome": "completed"})


async def test_turn_limit_is_counted(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, recorded, caplog
):
    turns, _, turn_limit, _ = recorded
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(["run_calculator"] * 10)

    with caplog.at_level("INFO", logger=_SUMMARY_LOGGER):
        result = await openai_responses_impl.create_openai_response(
            CreateResponseRequest(
                input="Test input",
                model="gpt-4o",
                tools=[
                    OpenAIResponseInputToolWebSearch(type="web_search"),
                    OpenAIResponseInputToolMCP(
                        server_label="calc", server_url="http://calc.example.com/mcp/calc", require_approval="never"
                    ),
                ],
                max_infer_iters=2,
            )
        )

    assert result.status == "incomplete"
    turn_limit.assert_called_once_with(1, {"model": "gpt-4o"})
    turns.assert_called_once_with(2, {"model": "gpt-4o", "outcome": "incomplete"})
    (summary,) = _summaries(caplog)
    assert summary["turn_limit_reached"] is True
    assert summary["incomplete_reason"] == "max_iterations_exceeded"


async def test_failed_listing_is_timed_with_its_outcome(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, recorded
):
    _, _, _, list_duration = recorded
    calc_server.list.side_effect = ConnectionError("calc is down")
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])

    await _create_with_calc(openai_responses_impl)

    (duration_call,) = list_duration.call_args_list
    assert duration_call.args[1] == {"server": "calc", "outcome": "error"}


async def test_caller_chosen_server_label_is_not_a_metric_value(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, recorded
):
    _, _, _, list_duration = recorded
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls([])

    await _create_with_calc(openai_responses_impl, server_label=f"label-{_MARKER}")

    (duration_call,) = list_duration.call_args_list
    assert duration_call.args[1] == {"server": "other", "outcome": "ok"}


async def test_response_that_raises_is_recorded_as_error(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, recorded, caplog
):
    turns, _, _, _ = recorded
    calc_server.list.side_effect = ConnectionError("server is down")

    with (
        caplog.at_level("INFO", logger=_SUMMARY_LOGGER),
        patch.object(streaming, "validate_mcp_endpoint"),
        pytest.raises(ConnectionError),
    ):
        await _create_with_calc(openai_responses_impl, server_label="docs")

    turns.assert_called_once_with(0, {"model": "unknown", "outcome": "error"})
    (summary,) = _summaries(caplog)
    assert summary["outcome"] == "error" and summary["turn_count"] == 0


async def test_unexpected_error_logs_frames_without_the_message(openai_responses_impl, mock_inference_api, caplog):
    mock_inference_api.openai_chat_completion.side_effect = RuntimeError(f"failed on {_MARKER}")

    stream = await openai_responses_impl.create_openai_response(
        CreateResponseRequest(input="Test input", model="gpt-4o", stream=True)
    )
    with caplog.at_level("ERROR"):
        events = [event async for event in stream]

    assert events[-1].type == "response.failed"
    errors = [r for r in caplog.records if r.name == "ogx.server_errors"]
    assert len(errors) == 1
    assert "RuntimeError" in str(errors[0].msg)
    assert _MARKER not in caplog.text


@pytest.mark.parametrize(
    "error, logged", [(RuntimeError(f"failed on {_MARKER}"), 1), (ValueError(f"bad value {_MARKER}"), 0)]
)
async def test_stream_that_fails_outside_the_loop_logs_server_errors_only(openai_responses_impl, caplog, error, logged):
    async def failing_stream(*_args, **_kwargs):
        raise error
        yield

    provider = TracerProvider()
    with patch.object(openai_responses_impl, "_create_streaming_response", failing_stream):
        stream = await openai_responses_impl.create_openai_response(
            CreateResponseRequest(input="Test input", model="gpt-4o", stream=True)
        )
    with caplog.at_level("ERROR"), provider.get_tracer("test").start_as_current_span("POST /v1/responses") as span:
        # The route answers with an error event for either.
        with pytest.raises(type(error)):
            await anext(stream)

    lines = [r for r in caplog.records if r.name == "ogx.server_errors"]
    assert len(lines) == logged
    assert (span.status.status_code is StatusCode.ERROR) == bool(logged)
    assert _MARKER not in caplog.text


async def test_unknown_model_is_labelled_unknown(openai_responses_impl, mock_inference_api, recorded, caplog):
    """The caller names the model; a name no call succeeded with never becomes a metric value."""
    turns, _, _, _ = recorded
    bogus = f"model-{_MARKER}"
    mock_inference_api.openai_chat_completion.side_effect = ModelNotFoundError(bogus)

    with caplog.at_level("INFO", logger=_SUMMARY_LOGGER), pytest.raises(ModelNotFoundError):
        await openai_responses_impl.create_openai_response(CreateResponseRequest(input="Test input", model=bogus))

    turns.assert_called_once_with(1, {"model": "unknown", "outcome": "error"})
    (summary,) = _summaries(caplog)
    assert _MARKER not in str(summary)


async def _first_event_then(openai_responses_impl, mock_inference_api, stop):
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(["run_calculator"])
    events = await _create_with_calc_stream(openai_responses_impl)
    await anext(events)
    await stop(events)


async def _create_with_calc_stream(openai_responses_impl):
    return await openai_responses_impl.create_openai_response(
        CreateResponseRequest(
            input="Test input",
            model="gpt-4o",
            tools=[
                OpenAIResponseInputToolMCP(
                    server_label="calc", server_url="http://calc.example.com/mcp/calc", require_approval="never"
                )
            ],
            stream=True,
        )
    )


async def test_closed_stream_logs_one_cancelled_summary(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, recorded, caplog
):
    turns, _, _, _ = recorded

    with caplog.at_level("INFO", logger=_SUMMARY_LOGGER):
        await _first_event_then(openai_responses_impl, mock_inference_api, lambda events: events.aclose())

    (summary,) = _summaries(caplog)
    assert summary["outcome"] == "cancelled"
    turns.assert_called_once()
    assert turns.call_args.args[1]["outcome"] == "cancelled"


async def test_cancelled_stream_logs_one_cancelled_summary(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, recorded, caplog
):
    """A task cancelled while the model call is in flight: the cancellation lands inside the generator."""
    turns, _, _, _ = recorded
    in_flight, never = asyncio.Event(), asyncio.Event()

    async def hanging_model_call(params):
        in_flight.set()
        await never.wait()

    mock_inference_api.openai_chat_completion.side_effect = hanging_model_call

    async def consume():
        async for _ in await _create_with_calc_stream(openai_responses_impl):
            pass

    with caplog.at_level("INFO", logger=_SUMMARY_LOGGER):
        task = asyncio.create_task(consume())
        await asyncio.wait_for(in_flight.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    (summary,) = _summaries(caplog)
    assert summary["outcome"] == "cancelled" and summary["turn_count"] == 1
    turns.assert_called_once_with(1, {"model": "unknown", "outcome": "cancelled"})
