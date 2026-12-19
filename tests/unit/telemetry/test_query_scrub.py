# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind

from ogx.telemetry.query_scrub import DropQueryStringSpanProcessor


@pytest.fixture
def tracer_and_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    provider.add_span_processor(DropQueryStringSpanProcessor())
    yield provider.get_tracer("test"), exporter
    provider.shutdown()


def test_server_span_loses_query_but_keeps_path(tracer_and_exporter):
    tracer, exporter = tracer_and_exporter
    attributes = {
        "url.path": "/v1/files",
        "url.query": "purpose=secret-value",
        "http.target": "/v1/files?purpose=secret-value",
        "http.url": "http://ogx:8321/v1/files?purpose=secret-value",
        "http.request.method": "GET",
    }
    with tracer.start_as_current_span("GET /v1/files", kind=SpanKind.SERVER, attributes=attributes):
        pass

    (span,) = exporter.get_finished_spans()
    assert "url.query" not in span.attributes
    assert span.attributes["url.path"] == "/v1/files"
    assert span.attributes["http.target"] == "/v1/files"
    assert span.attributes["http.url"] == "http://ogx:8321/v1/files"
    assert span.attributes["http.request.method"] == "GET"
    assert "secret-value" not in repr(dict(span.attributes))


def test_query_set_after_start_is_dropped(tracer_and_exporter):
    # The ASGI instrumentation sets its request attributes again after starting the span.
    tracer, exporter = tracer_and_exporter
    with tracer.start_as_current_span("GET /v1/files", kind=SpanKind.SERVER) as span:
        span.set_attributes({"url.path": "/v1/files", "url.query": "after=secret-value"})
        span.set_attribute("http.target", "/v1/files?after=secret-value")

    (finished,) = exporter.get_finished_spans()
    assert "url.query" not in finished.attributes
    assert finished.attributes["http.target"] == "/v1/files"
    assert "secret-value" not in repr(dict(finished.attributes))


def test_server_span_without_query_is_unchanged(tracer_and_exporter):
    tracer, exporter = tracer_and_exporter
    with tracer.start_as_current_span("GET /v1/models", kind=SpanKind.SERVER, attributes={"url.path": "/v1/models"}):
        pass

    (span,) = exporter.get_finished_spans()
    assert dict(span.attributes) == {"url.path": "/v1/models"}


def test_internal_request_span_is_scrubbed_too(tracer_and_exporter):
    tracer, exporter = tracer_and_exporter
    attributes = {"url.path": "/v1/files", "url.query": "a=secret-value"}
    with tracer.start_as_current_span("GET /v1/files", kind=SpanKind.INTERNAL, attributes=attributes):
        pass

    (span,) = exporter.get_finished_spans()
    assert dict(span.attributes) == {"url.path": "/v1/files"}
