# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The C16 submit is resent over a real socket (OMN-27952).

A loopback server drops the first POST without answering and answers the second
with a 202; ``send_once_more_if_unanswered`` over ``http_request`` must carry the
same body to both and return the 202. A refusing server is asked exactly once.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from omnibase_infra.handlers.c16_gateway_http import (
    http_request,
    send_once_more_if_unanswered,
)

pytestmark = pytest.mark.integration


def _serve(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/submit"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def flaky_gateway() -> Iterator[tuple[str, list[bytes]]]:
    bodies: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            bodies.append(self.rfile.read(int(self.headers["content-length"])))
            if len(bodies) == 1:
                self.close_connection = True
                self.connection.close()
                return
            payload = json.dumps({"workflow_id": "wf-1"}).encode()
            self.send_response(202)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args: object) -> None:
            return

    for url in _serve(Handler):
        yield url, bodies


@pytest.fixture
def refusing_gateway() -> Iterator[tuple[str, list[bytes]]]:
    bodies: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            bodies.append(self.rfile.read(int(self.headers["content-length"])))
            payload = b"no"
            self.send_response(500)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args: object) -> None:
            return

    for url in _serve(Handler):
        yield url, bodies


def test_a_dropped_submit_is_resent_with_the_same_body(
    flaky_gateway: tuple[str, list[bytes]],
) -> None:
    url, bodies = flaky_gateway
    body = {"correlation_id": "cid-1", "prompt": "p"}
    answer, resent = send_once_more_if_unanswered(
        lambda: http_request("POST", url, api_key="k", timeout=5.0, body=body)
    )
    assert resent is True
    assert answer[0] == 202
    assert len(bodies) == 2
    assert bodies[0] == bodies[1]


def test_a_gateway_refusal_is_asked_once(
    refusing_gateway: tuple[str, list[bytes]],
) -> None:
    url, bodies = refusing_gateway
    answer, resent = send_once_more_if_unanswered(
        lambda: http_request("POST", url, api_key="k", timeout=5.0, body={"a": 1})
    )
    assert resent is False
    assert answer[0] == 500
    assert len(bodies) == 1
