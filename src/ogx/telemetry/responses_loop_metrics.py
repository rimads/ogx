# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Metrics of the Responses agent loop, under their own meter so a deployment can export only them.

Attributes are limited to model, server label and outcome. The model is set only after a call to it
succeeded and the server label only when the operator configured it ("unknown" / "other" otherwise), so a
caller cannot add values; never prompts, tool data or ids of a caller.
"""

from opentelemetry import metrics

from .constants import (
    RESPONSES_LOOP_METER,
    RESPONSES_MCP_LIST_TOOLS_DURATION,
    RESPONSES_TOOL_CALLS,
    RESPONSES_TURN_LIMIT_TOTAL,
    RESPONSES_TURNS,
)

meter = metrics.get_meter(RESPONSES_LOOP_METER, version="1.0.0")

turns_per_response = meter.create_histogram(
    name=RESPONSES_TURNS,
    description="Model calls made for one response",
    unit="{call}",
    explicit_bucket_boundaries_advisory=[0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20],
)

tool_calls_per_response = meter.create_histogram(
    name=RESPONSES_TOOL_CALLS,
    description="Server-side tool calls attempted for one response",
    unit="{call}",
    explicit_bucket_boundaries_advisory=[0, 1, 2, 3, 4, 5, 8, 10, 15, 20, 30],
)

turn_limit_total = meter.create_counter(
    name=RESPONSES_TURN_LIMIT_TOTAL,
    description="Responses stopped because they reached max_infer_iters",
    unit="{response}",
)

mcp_list_tools_duration = meter.create_histogram(
    name=RESPONSES_MCP_LIST_TOOLS_DURATION,
    description="Time to list one MCP server's tools, by server label and outcome",
    unit="s",
    explicit_bucket_boundaries_advisory=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10],
)
