# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Keep request values off spans.

Two parts of a span can carry them, and OpenTelemetry has no setting for either:

- The ASGI instrumentation records the query string on every server span (`url.query`, and
  inside `http.target` / `http.url` under the old conventions). The path stays.
- A span that an exception ends gets the exception's message as its status description. Such a
  message can quote what was sent: pydantic and asyncpg errors do. The exception's type stays.
"""

import re

from opentelemetry import context as context_api
from opentelemetry import trace
from opentelemetry.attributes import BoundedAttributes
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.trace import Status
from opentelemetry.util import types

from ogx.log import get_logger

logger = get_logger(__name__, category="telemetry")

_DROPPED_KEYS = frozenset({"url.query"})
_URL_KEYS = frozenset({"http.target", "http.url"})

# The SDK writes "<exception type>: <message>".
_EXCEPTION_TYPE = re.compile(r"[A-Za-z_][\w.]*(?:Error|Exception)(?=:|$)")


class _QueryFreeAttributes(BoundedAttributes):
    """Span attributes that never hold a query string."""

    def _setitem_locked(self, key: str, value: types.AnyValue) -> None:
        if key in _DROPPED_KEYS:
            return
        if key in _URL_KEYS and isinstance(value, str):
            value = value.split("?", 1)[0]
        super()._setitem_locked(key, value)


class RequestValueSpanProcessor(SpanProcessor):
    """Keep query strings and exception messages off every span.

    Every span, not only SERVER ones: the ASGI instrumentation makes its request span INTERNAL
    when another span is already current.
    """

    def on_start(self, span: Span, parent_context: context_api.Context | None = None) -> None:
        # The ASGI instrumentation sets its attributes at start and again right after, so
        # filtering at start is not enough; the SDK has no public hook for attribute writes.
        attributes = getattr(span, "_attributes", None)
        if not isinstance(attributes, BoundedAttributes) or isinstance(attributes, _QueryFreeAttributes):
            return
        with attributes._lock:
            attributes.__class__ = _QueryFreeAttributes
            for key in _DROPPED_KEYS | _URL_KEYS:
                if key in attributes._dict:
                    attributes._setitem_locked(key, attributes._dict.pop(key))

    def _on_ending(self, span: Span) -> None:
        # Runs for every processor before any on_end, so exporters added earlier see the change.
        description = span.status.description
        if description:
            exception_type = _EXCEPTION_TYPE.match(description)
            span._status = Status(span.status.status_code, exception_type.group() if exception_type else None)

    def on_end(self, span: ReadableSpan) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


_installed = False


def install_span_scrubber() -> None:
    """Add the processor to the global SDK tracer provider, if one is installed (e.g. by opentelemetry-instrument)."""
    global _installed
    if _installed:
        return
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        return
    provider.add_span_processor(RequestValueSpanProcessor())
    _installed = True
    logger.debug("Dropping query strings and exception messages from spans")
