# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The host store reader runs as a real process against a real HTTP listener (OMN-24239).

The reader is a standard-library script that runner and standby hosts run with the system
python3, so this test starts it as its own interpreter process and points it at a local
listener that speaks the store's sign-in and read endpoints. Every value is synthetic.
"""

from __future__ import annotations

import json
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
        if self.headers.get("Authorization") != "Bearer synthetic-access":
            self._send(401, {})
        elif key not in HELD:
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


def _run(
    identity: Path, *names: str, command: tuple[str, ...] = ()
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            host_store.__file__,
            "--folder",
            "/shared/env",
            "--timeout-seconds",
            "10",
            str(identity),
            *names,
            *(("--", *command) if command else ()),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def _identity(tmp_path: Path, address: str) -> Path:
    path = tmp_path / "bootstrap.env"
    path.write_text(
        f"INFISICAL_ADDR={address}\n"
        "INFISICAL_PROJECT_ID=00000000-0000-4000-8000-000000000000\n"
        "INFISICAL_ENVIRONMENT_SLUG=dev\n"
        "INFISICAL_CLIENT_ID=synthetic-id\n"
        "INFISICAL_CLIENT_SECRET=synthetic-client-secret\n",
        encoding="utf-8",
    )
    return path


def test_the_reader_process_prints_the_stored_value_and_names_only_on_stderr(
    tmp_path: Path, store_address: str
) -> None:
    result = _run(_identity(tmp_path, store_address), "ONEX_MCP_ALLOWED_HOSTS")
    assert result.returncode == 0
    assert result.stdout == "export ONEX_MCP_ALLOWED_HOSTS=synthetic-host.invalid\n"
    assert "ONEX_MCP_ALLOWED_HOSTS" in result.stderr
    assert "synthetic-host" not in result.stderr


def test_the_reader_process_prints_nothing_when_one_name_is_missing(
    tmp_path: Path, store_address: str
) -> None:
    result = _run(
        _identity(tmp_path, store_address),
        "ONEX_MCP_ALLOWED_HOSTS",
        "ONEX_MCP_ALLOWED_ORIGINS",
    )
    assert result.returncode != 0
    assert result.stdout == ""
    assert "synthetic-host" not in result.stderr


def test_the_reader_process_starts_the_program_with_the_stored_value_and_prints_none(
    tmp_path: Path, store_address: str
) -> None:
    sink = tmp_path / "seen.txt"
    program = (
        "import os, pathlib, sys;"
        "pathlib.Path(sys.argv[1]).write_text(os.environ['ONEX_MCP_ALLOWED_HOSTS']);"
        "sys.exit(3)"
    )
    result = _run(
        _identity(tmp_path, store_address),
        "ONEX_MCP_ALLOWED_HOSTS",
        command=(sys.executable, "-c", program, str(sink)),
    )
    assert result.returncode == 3
    assert sink.read_text(encoding="utf-8") == "synthetic-host.invalid"
    assert result.stdout == ""
    assert "synthetic-host" not in result.stderr


def test_the_reader_process_starts_nothing_when_one_name_is_missing(
    tmp_path: Path, store_address: str
) -> None:
    sink = tmp_path / "seen.txt"
    result = _run(
        _identity(tmp_path, store_address),
        "ONEX_MCP_ALLOWED_HOSTS",
        "ONEX_MCP_ALLOWED_ORIGINS",
        command=(
            sys.executable,
            "-c",
            "import sys, pathlib; pathlib.Path(sys.argv[1]).touch()",
            str(sink),
        ),
    )
    assert result.returncode != 0
    assert not sink.exists()
    assert result.stdout == ""
