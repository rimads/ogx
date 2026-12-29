# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""One log line per server error, without the values of the request that hit it.

Exception messages can quote what was sent (pydantic and asyncpg errors do), so a line holds the
exceptions' types and frames only. It has its own logging category, `server_errors`, so that
`OGX_LOGGING=all=critical,server_errors=error` silences everything else.
"""

import traceback

from opentelemetry import trace

from ogx.log import get_logger

logger = get_logger(name="ogx.server_errors", category="server_errors")


def log_server_error(event: str, exc: BaseException, route: str | None = None) -> None:
    """Log that `exc` failed a request. `route` is its template: a path can hold what a caller typed."""
    span_context = trace.get_current_span().get_span_context()
    logger.error(
        event,
        error_type=type(exc).__name__,
        route=route,
        trace_id=format(span_context.trace_id, "032x") if span_context.is_valid else None,
        traceback=traceback_without_messages(exc),
    )


def traceback_without_messages(exc: BaseException) -> str:
    """The types and frames of an exception, its causes and a group's members, without messages."""
    parts: list[str] = []
    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        frames = "".join(traceback.format_tb(current.__traceback__))
        parts.append(f"{type(current).__module__}.{type(current).__qualname__}\n{frames}")
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        cause = current.__cause__ or current.__context__
        if cause is not None:
            pending.append(cause)
    return "\nCaused by: ".join(parts)
