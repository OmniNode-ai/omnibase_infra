# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The C16 deploy-agent read crosses a real socket (OMN-19181).

The unit suite (``tests/ci/test_c16_deploy_retry_omn19181.py``) injects the agent
reader. Nothing there opens a connection, so a real ``/health`` body, a non-JSON
body and a closed port were never shown to land where ``retry_reason`` expects:
a snapshot, or None. This module serves the recorded deploy-agent response from
a loopback ``ThreadingHTTPServer`` and reads it with ``read_deploy_agent``.
"""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from omnibase_infra.handlers.c16_deploy_retry import (
    RetryPolicy,
    busy_reason,
    read_deploy_agent,
    retry_reason,
)

pytestmark = pytest.mark.integration

RECORDED = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "omn19181"
    / "deploy_agent_health_recorded.json"
)


def _serve(body: bytes, status: int = 200) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def recorded_agent() -> Iterator[str]:
    # The agent answers GET /health with the health object itself.
    yield from _serve(json.dumps(json.loads(RECORDED.read_text())["health"]).encode())


@pytest.fixture
def garbage_agent() -> Iterator[str]:
    yield from _serve(b"not json at all")


@pytest.fixture
def closed_port_url() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def test_recorded_health_is_read_over_a_socket(recorded_agent: str) -> None:
    snapshot = read_deploy_agent(recorded_agent, 5.0)
    assert snapshot is not None
    assert snapshot["health"] == json.loads(RECORDED.read_text())["health"]


def test_idle_recorded_agent_is_not_busy_and_grants_no_retry(
    recorded_agent: str,
) -> None:
    snapshot = read_deploy_agent(recorded_agent, 5.0)
    assert busy_reason(snapshot, "") is None
    policy = RetryPolicy(
        agent_url=recorded_agent,
        lane="",
        wait_seconds=0.0,
        sleep=lambda _: None,
        now=lambda: datetime.now(UTC),
    )
    assert retry_reason(policy, datetime.now(UTC)) == ""


def test_non_json_body_reads_as_none(garbage_agent: str) -> None:
    assert read_deploy_agent(garbage_agent, 5.0) is None


def test_closed_port_reads_as_none_not_an_exception(closed_port_url: str) -> None:
    assert read_deploy_agent(closed_port_url, 2.0) is None
