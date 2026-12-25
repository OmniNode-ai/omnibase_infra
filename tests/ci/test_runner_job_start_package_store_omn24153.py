# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A restarting lab package store does not fail a job (OMN-24153 AC4, AC6).

The job-start hook waits for the first store and otherwise sets the address of
the second one. Each test runs the hook's own package-cache section under the
hook's shell options, against real sockets. The second store has no default
address, so the runner environment supplies it.
"""

from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

HOOK = (
    Path(__file__).resolve().parents[2] / "docker" / "runners" / "runner-job-started.sh"
)


def _handler(status: int) -> type[BaseHTTPRequestHandler]:
    class Index(BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            self.send_response(status)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    return Index


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _url(port: int) -> str:
    return f"http://127.0.0.1:{port}/root/pypi/+simple/"


@contextmanager
def _store(port: int, *, after: float = 0.0, status: int = 200) -> Iterator[None]:
    """A store that starts listening ``after`` seconds from now; refuses until then."""
    servers: list[HTTPServer] = []

    def start() -> None:
        server = HTTPServer(("127.0.0.1", port), _handler(status))
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()

    timer = threading.Timer(after, start)
    if after:
        timer.start()
    else:
        start()
    try:
        yield
    finally:
        timer.cancel()
        if after:
            timer.join()
        for server in servers:
            server.shutdown()
            server.server_close()


def _wire(tmp_path: Path, first: str, second: str | None, wait: int) -> str:
    hook = HOOK.read_text(encoding="utf-8")
    section = hook[
        hook.index('\n_C1_PYPI_INDEX="') : hook.index(
            "\n# OMN-17427 -- runner TMPDIR reaper"
        )
    ]
    github_env = tmp_path / "github_env"
    github_env.touch()
    env = {
        "PATH": os.environ["PATH"],
        "GITHUB_ENV": str(github_env),
        "OMNI_PYPI_CACHE_INDEX": first,
        "OMNI_PYPI_CACHE_WAIT": str(wait),
        "OMNI_PYPI_CACHE_AUDIT": str(tmp_path / "audit.log"),
    }
    if second is not None:
        env["OMNI_PYPI_CACHE_SECOND_INDEX"] = second
    script = (
        "set -euo pipefail\n"
        '_c2_budget_timeout() { printf "%s" "$1"; }\n'
        f"{section}\nwire_pypi_cache\n"
    )
    subprocess.run(["bash", "-c", script], env=env, check=True, timeout=60)
    return github_env.read_text(encoding="utf-8")


def test_refusing_first_store_picks_the_second(tmp_path: Path) -> None:
    first, second = _free_port(), _free_port()
    with _store(second):
        wired = _wire(tmp_path, _url(first), _url(second), wait=1)

    assert f"UV_INDEX={_url(second)}\n" in wired
    assert f"PIP_INDEX_URL={_url(second)}\n" in wired


def test_first_store_that_comes_back_within_the_wait_is_used(tmp_path: Path) -> None:
    first, second = _free_port(), _free_port()
    with _store(second), _store(first, after=1.5):
        wired = _wire(tmp_path, _url(first), _url(second), wait=10)

    assert f"UV_INDEX={_url(first)}\n" in wired


def test_both_stores_refusing_leaves_the_job_on_pypi(tmp_path: Path) -> None:
    wired = _wire(tmp_path, _url(_free_port()), _url(_free_port()), wait=1)

    assert wired == ""


def test_no_second_address_leaves_the_job_on_pypi(tmp_path: Path) -> None:
    wired = _wire(tmp_path, _url(_free_port()), None, wait=1)

    assert wired == ""


def test_unresolvable_first_store_is_not_waited_for(tmp_path: Path) -> None:
    second = _free_port()
    started = time.monotonic()
    with _store(second):
        wired = _wire(
            tmp_path, "http://store.invalid/root/pypi/+simple/", _url(second), wait=30
        )

    assert f"UV_INDEX={_url(second)}\n" in wired
    assert time.monotonic() - started < 20


@pytest.mark.live_contact(
    "tests/ci/fixtures/ci_live_contact/package_store_index_head_omn24153.json"
)
def test_recorded_second_store_answer_is_wired(
    recorded_response: dict[str, Any], tmp_path: Path
) -> None:
    status = int(recorded_response["response"]["second_store"]["status"])
    port = _free_port()
    with _store(port, status=status):
        wired = _wire(tmp_path, _url(_free_port()), _url(port), wait=1)

    assert f"UV_INDEX={_url(port)}\n" in wired
