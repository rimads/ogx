# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Per-response metrics and the summary line: counts only, labelled by model, server and outcome."""

import logging
from unittest.mock import patch

import pytest

from ogx.providers.inline.responses.builtin.responses import streaming
from ogx_api.openai_responses import OpenAIResponseInputToolMCP, OpenAIResponseInputToolWebSearch
from ogx_api.responses.models import CreateResponseRequest
from tests.unit.providers.responses.builtin.test_openai_responses_agent_capped import (
    _create_with_calc,
    _scripted_tool_calls,
)
from tests.unit.providers.responses.builtin.test_openai_responses_agent_capped import (
    calc_server as calc_server,  # the fixture, registered under its own name
)


@pytest.fixture
def recorded():
    with (
        patch.object(streaming.turns_per_response, "record") as turns,
        patch.object(streaming.tool_calls_per_response, "record") as tool_calls,
        patch.object(streaming.turn_limit_total, "add") as turn_limit,
        patch.object(streaming.mcp_list_tools_duration, "record") as list_duration,
    ):
        yield turns, tool_calls, turn_limit, list_duration


def _summary(caplog) -> dict:
    (record,) = [r for r in caplog.records if r.name == "ogx.responses.summary"]
    assert isinstance(record.msg, dict)
    return record.msg


async def test_counts_turns_and_tool_calls(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, recorded, caplog
):
    turns, tool_calls, turn_limit, list_duration = recorded
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(["run_calculator", "run_calculator"])

    with caplog.at_level(logging.INFO, logger="ogx.responses.summary"):
        result = await _create_with_calc(openai_responses_impl)

    assert result.status == "completed"
    turns.assert_called_once_with(3, {"model": "gpt-4o", "outcome": "completed"})
    tool_calls.assert_called_once_with(2, {"model": "gpt-4o", "outcome": "completed"})
    turn_limit.assert_not_called()
    (duration_call,) = list_duration.call_args_list
    assert duration_call.args[1] == {"server": "calc", "outcome": "ok"}
    summary = _summary(caplog)
    assert {k: summary[k] for k in ("turn_count", "tool_call_count", "turn_limit_reached", "outcome")} == {
        "turn_count": 3,
        "tool_call_count": 2,
        "turn_limit_reached": False,
        "outcome": "completed",
    }
    assert summary["finish_reason"] == "stop"
    # Never the prompt, the tool arguments or the tool result.
    rendered = str(summary)
    assert "Test input" not in rendered and "query" not in rendered and "42" not in rendered


async def test_turn_limit_is_counted(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, recorded, caplog
):
    turns, _, turn_limit, _ = recorded
    mock_inference_api.openai_chat_completion.side_effect = _scripted_tool_calls(["run_calculator"] * 10)

    with caplog.at_level(logging.INFO, logger="ogx.responses.summary"):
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
    summary = _summary(caplog)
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


async def test_response_that_raises_is_recorded_as_error(
    openai_responses_impl, mock_inference_api, web_search_tool, calc_server, recorded
):
    turns, _, _, _ = recorded
    calc_server.list.side_effect = ConnectionError("server is down")

    with patch.object(streaming, "validate_mcp_endpoint"), pytest.raises(ConnectionError):
        await _create_with_calc(openai_responses_impl, server_label="docs")

    turns.assert_called_once_with(0, {"model": "gpt-4o", "outcome": "error"})
