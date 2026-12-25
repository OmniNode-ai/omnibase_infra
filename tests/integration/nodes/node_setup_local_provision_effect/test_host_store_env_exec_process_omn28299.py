# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The store reader, run as a unit runs it, becomes the command it starts (OMN-28299).

The reader is its own process and reads a value over a real socket. A stop signal sent to
that one process id must then end the command, with nothing left between them.
"""

from __future__ import annotations

import json
import os
import signal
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

REPORT_AND_WAIT = (
    "import os, time; print(os.getpid(), os.environ['K3S_TOKEN'], flush=True); "
    "time.sleep(120)"
)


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
def store_address() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Store)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_a_stop_signal_to_the_reader_id_ends_the_command_it_started(
    tmp_path: Path, store_address: str
) -> None:
    identity = tmp_path / "identity"
    identity.write_text(
        "".join(
            f"{name}={store_address if name == 'INFISICAL_ADDR' else 'synthetic'}\n"
            for name in host_store.IDENTITY_NAMES
        )
    )
    started = subprocess.Popen(
        [
            sys.executable,
            str(host_store.__file__),
            str(identity),
            "--folder",
            "/f",
            "--timeout-seconds",
            "5",
            "K3S_TOKEN",
            "--",
            sys.executable,
            "-c",
            REPORT_AND_WAIT,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={},
        start_new_session=True,
    )
    try:
        assert started.stdout is not None
        command_pid, token = started.stdout.readline().split()
        assert (int(command_pid), token) == (started.pid, "from-the-store")
        started.send_signal(signal.SIGTERM)
        assert started.wait(timeout=30) == -signal.SIGTERM
    finally:
        # The group holds the reader and anything it started, so a failure leaves nothing.
        try:
            os.killpg(started.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # The group is already empty, which is the passing case.
        started.communicate(timeout=30)
