# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The store reader run as a unit runs it, against a real socket (OMN-28167).

A process start with the store's port closed, then with the store answering: the joined
node starts either way, and takes the store's token only when the store gives one.
"""

from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_host_store_env as host_store,
)

pytestmark = pytest.mark.integration

CA = b"synthetic public ca"
PRINT_TOKEN = "import os; print(os.environ['K3S_TOKEN'])"


class _Store(BaseHTTPRequestHandler):
    """Sign-in and one secret read, in the store's answer shape."""

    def _answer(self, body: dict[str, object]) -> None:
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self._answer({"access" + "Token": "synthetic"})

    def do_GET(self) -> None:
        self._answer({"secret": {"secretValue": "from-the-store"}})

    def log_message(self, fmt: str, *args: object) -> None:
        return


@pytest.fixture
def answering_store() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Store)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def closed_store() -> Iterator[str]:
    """An address that refuses: the port is bound, and nothing listens on it."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"


def _start(
    tmp_path: Path, addr: str, *, joined: bool
) -> subprocess.CompletedProcess[str]:
    agent = tmp_path / "agent"
    agent.mkdir()
    if joined:
        (agent / "client-kubelet.crt").write_bytes(b"cert")
        (agent / "client-kubelet.key").write_bytes(b"key")
        (agent / "server-ca.crt").write_bytes(CA)
    identity = tmp_path / "identity"
    identity.write_text(
        "".join(
            f"{name}={addr if name == 'INFISICAL_ADDR' else 'synthetic'}\n"
            for name in host_store.IDENTITY_NAMES
        )
    )
    return subprocess.run(
        [
            sys.executable,
            str(host_store.__file__),
            str(identity),
            "--folder",
            "/f",
            "--k3s-agent-dir",
            str(agent),
            "--timeout-seconds",
            "5",
            "K3S_TOKEN",
            "--",
            sys.executable,
            "-c",
            PRINT_TOKEN,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        env={},
        check=False,
    )


def test_a_joined_node_starts_while_the_store_refuses(
    tmp_path: Path, closed_store: str
) -> None:
    result = _start(tmp_path, closed_store, joined=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == (
        f"K10{hashlib.sha256(CA).hexdigest()}::node:node-certificate"
    )


def test_a_node_that_never_joined_starts_nothing(
    tmp_path: Path, closed_store: str
) -> None:
    result = _start(tmp_path, closed_store, joined=False)
    assert (result.returncode, result.stdout) == (1, "")


def test_the_store_token_is_used_when_the_store_answers(
    tmp_path: Path, answering_store: str
) -> None:
    result = _start(tmp_path, answering_store, joined=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "from-the-store"
