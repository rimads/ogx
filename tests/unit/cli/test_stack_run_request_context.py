# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""
A request must start in its own context, never an earlier request's.

After a request body over uvicorn's 64 KiB high-water mark, asyncio runs later requests on the
connection in a copy of that request's context (python/cpython#140947). OpenTelemetry's server
instrumentation then finds a current span, skips the new request's traceparent and baggage, and
its model calls carry the first caller's identity.
"""

import argparse
import asyncio
import json
import socket
from pathlib import Path
from unittest.mock import patch

import httpx2
import uvicorn
import yaml
from opentelemetry import baggage, trace
from opentelemetry import context as otel_context
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.propagators.composite import CompositePropagator
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from ogx.cli.stack.run import _uvicorn_run

PROPAGATOR = CompositePropagator([TraceContextTextMapPropagator(), W3CBaggagePropagator()])
LARGE_BODY = b"x" * 200_000  # over uvicorn's 64 KiB high-water mark


def _ogx_uvicorn_options(tmp_path: Path) -> dict:
    """The keyword arguments `ogx run` gives uvicorn.run, minus where to listen."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump({"version": 2, "distro_name": "ctx-test", "apis": [], "providers": {}}))
    args = argparse.Namespace(insecure=True, port=None)
    with patch("ogx.cli.stack.run.uvicorn.run") as run:
        _uvicorn_run(config_file, args, argparse.ArgumentParser())
    options = dict(run.call_args.kwargs)
    for key in ("factory", "host", "port", "lifespan", "log_level", "workers"):
        options.pop(key, None)
    return options


async def _identity_app(scope, receive, send):
    """Reports the PUID a model call made by this request would carry.

    Mirrors OpenTelemetry's ASGI instrumentation (_start_internal_or_server_span in
    opentelemetry/instrumentation/utils.py, 0.66b2): extract the incoming context only when
    no span is current, then read the body inside it.
    """
    if scope["type"] != "http":
        return
    token = None
    if trace.get_current_span() is trace.INVALID_SPAN:
        headers = {k.decode(): v.decode() for k, v in scope["headers"]}
        token = otel_context.attach(PROPAGATOR.extract(headers))
    try:
        puid = baggage.get_baggage("avey.puid")
        more_body = True
        while more_body:
            more_body = (await receive()).get("more_body", False)
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": json.dumps({"puid": puid}).encode()})
    finally:
        if token is not None:
            otel_context.detach(token)


def _caller(puid: str, trace_id: str) -> dict[str, str]:
    return {"traceparent": f"00-{trace_id}-00f067aa0ba902b7-01", "baggage": f"avey.puid={puid}"}


async def _puids_on_one_connection(options: dict) -> list[str]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    config = uvicorn.Config(
        _identity_app,
        host="127.0.0.1",
        port=port,
        http="h11",
        loop="asyncio",
        lifespan="off",
        log_level="warning",
        **options,
    )
    server = uvicorn.Server(config)
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        seen = []
        async with httpx2.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", limits=httpx2.Limits(max_connections=1)
        ) as c:
            calls = [
                ("puid-synthetic-a", "4bf92f3577b34da6a3ce929d0e0e4736", LARGE_BODY),
                ("puid-synthetic-b", "5bf92f3577b34da6a3ce929d0e0e4737", b"{}"),
                ("puid-synthetic-c", "6bf92f3577b34da6a3ce929d0e0e4738", b"{}"),
            ]
            for puid, trace_id, body in calls:
                r = await c.post("/v1/responses", headers=_caller(puid, trace_id), content=body)
                seen.append(r.json()["puid"])
        return seen
    finally:
        server.should_exit = True
        await serving
        sock.close()


async def test_large_body_leaks_context_without_reset():
    # Pins the hazard the server option guards against, so a uvicorn fix shows up here.
    seen = await _puids_on_one_connection({})
    assert seen == ["puid-synthetic-a", "puid-synthetic-a", "puid-synthetic-a"]


async def test_each_request_keeps_its_own_identity_after_a_large_body(tmp_path: Path):
    seen = await _puids_on_one_connection(_ogx_uvicorn_options(tmp_path))
    assert seen == ["puid-synthetic-a", "puid-synthetic-b", "puid-synthetic-c"]


def test_ogx_run_starts_each_request_in_a_fresh_context(tmp_path: Path):
    assert _ogx_uvicorn_options(tmp_path).get("reset_contextvars") is True
