# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A systemd unit starts its program with its settings read from the store (OMN-24239).

A unit cannot ``eval`` the reader's export lines, so a unit that dropped its
``EnvironmentFile=`` starts its program through the reader instead:
``runtime_host_store_env.py <identity> --folder F --timeout-seconds S NAME[=KEY] ... -- PROGRAM ARGS``.
The reader reads every name, then replaces itself with the program, the names set in
its environment. No value is printed on stdout or stderr, and when one name cannot be
read the program is never started. Every value here is synthetic.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_host_store_env as host_store,
)

pytestmark = pytest.mark.unit

ARGS = ("--folder", "/shared/env", "--timeout-seconds", "7")
HELD = {
    "H201_PR_QUEUE_PORT": "8890",
    "H201_HOOK_CLOUD_FORWARD_INGEST_TOKEN": "synthetic-ingest-token",
}
IDENTITY = (
    "INFISICAL_ADDR={addr}\n"
    "INFISICAL_PROJECT_ID=00000000-0000-4000-8000-000000000000\n"
    "INFISICAL_ENVIRONMENT_SLUG=dev\n"
    "INFISICAL_CLIENT_ID=synthetic-id\n"
    "INFISICAL_CLIENT_SECRET=synthetic-client-secret\n"
)


class _Exec:
    """Stands in for ``os.execvpe``: records the call instead of replacing the process."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], dict[str, str]]] = []

    def __call__(self, file: str, args: list[str], env: Mapping[str, str]) -> None:
        self.calls.append((file, list(args), dict(env)))


def _fake_call(held: Mapping[str, str]) -> Any:
    def call(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> dict[str, Any]:
        if url.endswith("/api/v1/auth/universal-auth/login"):
            return {"accessToken": "synthetic-access"}
        key = url.split("/api/v3/secrets/raw/", 1)[1].split("?", 1)[0]
        if key not in held:
            raise OSError("store answered HTTP 404")
        return {"secret": {"secretKey": key, "secretValue": held[key]}}

    return call


@pytest.fixture
def identity_file(tmp_path: Path) -> Path:
    path = tmp_path / "bootstrap.env"
    path.write_text(IDENTITY.format(addr="http://store.invalid:8880"), encoding="utf-8")
    return path


@pytest.fixture
def execed(monkeypatch: pytest.MonkeyPatch) -> _Exec:
    fake = _Exec()
    monkeypatch.setattr(host_store, "_call", _fake_call(HELD))
    monkeypatch.setattr(host_store.os, "execvpe", fake)
    return fake


def test_the_program_after_the_separator_starts_with_the_names_set(
    execed: _Exec, identity_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = host_store.main(
        [
            str(identity_file),
            *ARGS,
            "PR_QUEUE_PORT=H201_PR_QUEUE_PORT",
            "--",
            "/usr/bin/python3",
            "serve.py",
            "--port",
            "from-env",
        ],
        environ={"HOME": "/home/lab", "PATH": "/usr/bin"},
    )
    out, err = capsys.readouterr()
    assert rc == 0
    assert execed.calls == [
        (
            "/usr/bin/python3",
            ["/usr/bin/python3", "serve.py", "--port", "from-env"],
            {"HOME": "/home/lab", "PATH": "/usr/bin", "PR_QUEUE_PORT": "8890"},
        )
    ]
    assert out == ""
    assert "8890" not in err
    assert "resolved=PR_QUEUE_PORT" in err


def test_one_unanswered_name_never_starts_the_program(
    execed: _Exec, identity_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = host_store.main(
        [
            str(identity_file),
            *ARGS,
            "PR_QUEUE_PORT=H201_PR_QUEUE_PORT",
            "PR_QUEUE_LISTEN=H201_PR_QUEUE_LISTEN",
            "--",
            "/bin/true",
        ],
        environ={},
    )
    out, err = capsys.readouterr()
    assert (rc, out, execed.calls) == (1, "", [])
    assert "PR_QUEUE_LISTEN=H201_PR_QUEUE_LISTEN" in err


def test_only_unset_keeps_the_environment_value_for_the_program(
    execed: _Exec, identity_file: Path
) -> None:
    rc = host_store.main(
        [
            str(identity_file),
            *ARGS,
            "--only-unset",
            "PR_QUEUE_PORT=H201_PR_QUEUE_PORT",
            "--",
            "/bin/true",
        ],
        environ={"PR_QUEUE_PORT": "9999"},
    )
    assert rc == 0
    assert execed.calls[0][2]["PR_QUEUE_PORT"] == "9999"


def test_a_separator_with_no_program_is_a_usage_error(
    execed: _Exec, identity_file: Path
) -> None:
    rc = host_store.main([str(identity_file), *ARGS, "PR_QUEUE_PORT", "--"], environ={})
    assert (rc, execed.calls) == (64, [])


class _StoreHandler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        return

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._send(200, {"accessToken": "synthetic-access"})

    def do_GET(self) -> None:
        key = self.path.split("/api/v3/secrets/raw/", 1)[1].split("?", 1)[0]
        if key in HELD:
            self._send(200, {"secret": {"secretKey": key, "secretValue": HELD[key]}})
        else:
            self._send(404, {"message": "not found"})


@pytest.fixture
def store_addr() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _StoreHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_the_started_program_reads_the_value_in_a_real_process(
    tmp_path: Path, store_addr: str
) -> None:
    """By path, with no installed package, the way a unit's ExecStart runs it."""
    copy = tmp_path / "runtime_host_store_env.py"
    copy.write_text(
        Path(host_store.__file__).read_text(encoding="utf-8"), encoding="utf-8"
    )
    identity = tmp_path / "bootstrap.env"
    identity.write_text(IDENTITY.format(addr=store_addr), encoding="utf-8")
    probe = (
        "import hashlib, os; "
        "print(hashlib.sha256(os.environ['HOOK_CLOUD_FORWARD_INGEST_TOKEN'].encode()).hexdigest())"
    )
    ran = subprocess.run(
        [
            sys.executable,
            "-I",
            str(copy),
            str(identity),
            *ARGS,
            "HOOK_CLOUD_FORWARD_INGEST_TOKEN=H201_HOOK_CLOUD_FORWARD_INGEST_TOKEN",
            "--",
            sys.executable,
            "-I",
            "-c",
            probe,
        ],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": os.environ.get("PATH", "/usr/bin")},
        timeout=60,
    )
    assert ran.returncode == 0, ran.stderr
    want = hashlib.sha256(HELD["H201_HOOK_CLOUD_FORWARD_INGEST_TOKEN"].encode())
    assert ran.stdout.strip() == want.hexdigest()
    assert "synthetic" not in ran.stderr
