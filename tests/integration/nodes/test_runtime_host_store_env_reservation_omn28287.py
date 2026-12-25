# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The reader, run as a host runs it, reserves the stored amount over real HTTP (OMN-28287)."""

from __future__ import annotations

import json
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

RESERVED_KEY = "K3S_SYSTEM_RESERVED_MEMORY_H1"


class _Store(BaseHTTPRequestHandler):
    """A loopback stand-in for the settings store: sign-in, one token and one record."""

    records: dict[str, str] = {}

    def _answer(self, status: int, body: dict[str, object]) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self._answer(200, {"accessToken": "synthetic"})

    def do_GET(self) -> None:
        key = self.path.partition("?")[0].rsplit("/", 1)[1]
        if key not in self.records:
            self._answer(404, {})
            return
        self._answer(200, {"secret": {"secretValue": self.records[key]}})

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def store() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Store)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize(
    ("record", "appended"),
    [
        ("3Gi", ["--kubelet-arg=system-reserved=memory=3Gi"]),
        (None, []),
    ],
)
def test_the_started_command_gets_the_stored_reservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    store: str,
    record: str | None,
    appended: list[str],
) -> None:
    records = {"K3S_TOKEN": "synthetic-token"}
    if record is not None:
        records[RESERVED_KEY] = record
    monkeypatch.setattr(_Store, "records", records)
    identity = tmp_path / "identity"
    identity.write_text(
        "".join(
            f"{name}={store if name == 'INFISICAL_ADDR' else 'synthetic'}\n"
            for name in host_store.IDENTITY_NAMES
        )
    )
    script = "import json, sys; print(json.dumps(sys.argv[1:]))"

    run = subprocess.run(
        [
            sys.executable,
            str(Path(host_store.__file__)),
            str(identity),
            "--folder",
            "/f",
            "--timeout-seconds",
            "10",
            "--k3s-reserved-memory",
            RESERVED_KEY,
            "K3S_TOKEN",
            "--",
            sys.executable,
            "-c",
            script,
            "--data-dir",
            "/d",
        ],
        env={},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == ["--data-dir", "/d", *appended]
    assert f"key={RESERVED_KEY}" in run.stderr
