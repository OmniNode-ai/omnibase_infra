# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The host store reader falls through its address list as a real process (OMN-24239, AC15).

The reader starts as its own interpreter process against real sockets: a port nothing
listens on stands for the store host that left the network, and a local HTTP listener
speaks the store's sign-in and read endpoints. Every value is synthetic.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_host_store_env as host_store,
)

pytestmark = pytest.mark.integration

HELD = {"ONEX_MCP_ALLOWED_HOSTS": "synthetic-host.invalid"}


class _Store(BaseHTTPRequestHandler):
    def _send(self, status: int, body: dict[str, object]) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self._send(200, {"accessToken": "synthetic-access"})

    def do_GET(self) -> None:
        key = self.path.split("/api/v3/secrets/raw/", 1)[1].split("?", 1)[0]
        if key not in HELD:
            self._send(404, {})
        else:
            self._send(200, {"secret": {"secretKey": key, "secretValue": HELD[key]}})

    def log_message(self, fmt: str, *args: object) -> None:
        return


@pytest.fixture
def store_address() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _Store)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _dead_addresses(count: int) -> list[str]:
    """``count`` different addresses on this machine that refuse connections.

    Every probe stays bound until all ports are read: a port released before the
    next bind can be handed out again, and the reader drops a repeated address.
    """
    probes = [socket.socket() for _ in range(count)]
    try:
        for probe in probes:
            probe.bind(("127.0.0.1", 0))
        return [f"http://127.0.0.1:{probe.getsockname()[1]}" for probe in probes]
    finally:
        for probe in probes:
            probe.close()


def _identity(tmp_path: Path, addresses: list[str]) -> Path:
    path = tmp_path / "bootstrap.env"
    path.write_text(
        f"INFISICAL_ADDR={addresses[0]}\n"
        f"INFISICAL_ADDR_FALLBACKS={','.join(addresses[1:])}\n"
        "INFISICAL_PROJECT_ID=00000000-0000-4000-8000-000000000000\n"
        "INFISICAL_ENVIRONMENT_SLUG=dev\n"
        "INFISICAL_CLIENT_ID=synthetic-id\n"
        "INFISICAL_CLIENT_SECRET=synthetic-client-secret\n",
        encoding="utf-8",
    )
    return path


def _run(identity: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            host_store.__file__,
            "--folder",
            "/shared/env",
            "--timeout-seconds",
            "10",
            str(identity),
            "ONEX_MCP_ALLOWED_HOSTS",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_the_reader_process_answers_from_the_second_address_when_the_first_is_down(
    tmp_path: Path, store_address: str
) -> None:
    result = _run(_identity(tmp_path, [*_dead_addresses(1), store_address]))
    assert result.returncode == 0
    assert result.stdout == "export ONEX_MCP_ALLOWED_HOSTS=synthetic-host.invalid\n"
    assert "synthetic" not in result.stderr


def test_the_reader_process_names_every_address_it_tried_when_none_answers(
    tmp_path: Path,
) -> None:
    first, second = _dead_addresses(2)
    result = _run(_identity(tmp_path, [first, second]))
    assert result.returncode == 1
    assert result.stdout == ""
    for address in (first, second):
        assert address.removeprefix("http://") in result.stderr
    assert "synthetic" not in result.stderr
