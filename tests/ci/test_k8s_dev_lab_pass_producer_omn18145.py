# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The lab-side producer dispatches only for a proven build (OMN-18145).

The registry answers are recorded bytes of the lab registry, served over a real
local socket; the write command is a stand-in executable that records its argv.
"""

from __future__ import annotations

import asyncio
import json
import stat
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from omnibase_infra.handlers.handler_k8s_dev_lab_pass import HandlerK8sDevLabPass
from omnibase_infra.models.model_k8s_dev_lab_pass_request import (
    ModelK8sDevLabPassRequest,
)

pytestmark = pytest.mark.unit

ARTIFACT = "tests/ci/fixtures/k8s_dev_lab_image_omn18145.json"
RECORDING = Path(__file__).resolve().parents[2] / ARTIFACT


@contextmanager
def _registry(recording: dict[str, Any]) -> Iterator[str]:
    class Replay(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            key = "manifest" if "/manifests/" in self.path else "config_blob"
            body = json.dumps(recording[key]).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Replay)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def _publish(
    tmp_path: Path,
    recording: dict[str, Any],
    *,
    namespace: str = "proven-ns",
    write_record: bool = True,
    exit_code: int = 0,
) -> tuple[Any, list[str]]:
    record = tmp_path / "proven.json"
    if write_record:
        record.write_text(
            json.dumps(
                {
                    "namespace": namespace,
                    "tag": recording["tag"],
                    "proven_at": "2026-12-22T06:40:00Z",
                }
            ),
            encoding="utf-8",
        )
    seen = tmp_path / "argv"
    command = tmp_path / "onex"
    command.write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$@" > "{seen}"\nexit {exit_code}\n',
        encoding="utf-8",
    )
    command.chmod(command.stat().st_mode | stat.S_IXUSR)
    with _registry(recording) as url:
        request = ModelK8sDevLabPassRequest(
            proven_build_path=str(record),
            registry_url=url,
            registry_repository="recorded/runtime",
            namespace="proven-ns",
            writer_lane="test",
            onex_command=str(command),
        )
        result = asyncio.run(HandlerK8sDevLabPass().handle(request))
    argv = seen.read_text(encoding="utf-8").splitlines() if seen.exists() else []
    return result, argv


@pytest.mark.live_contact("tests/ci/fixtures/k8s_dev_lab_image_omn18145.json")
def test_proven_build_dispatches_its_image_revision(
    tmp_path: Path, recorded_response: dict[str, Any]
) -> None:
    result, argv = _publish(tmp_path, recorded_response)
    labels = recorded_response["config_blob"]["config"]["Labels"]
    sha = labels["org.opencontainers.image.revision"]
    assert result.success, result.error_message
    assert result.sha == sha
    assert f"sha={sha}" in argv
    assert f"tag={recorded_response['tag']}" in argv


@pytest.mark.parametrize("case", ["no-record", "other-namespace", "refused-dispatch"])
def test_nothing_is_published(tmp_path: Path, case: str) -> None:
    result, argv = _publish(
        tmp_path,
        json.loads(RECORDING.read_text(encoding="utf-8")),
        namespace="other-ns" if case == "other-namespace" else "proven-ns",
        write_record=case != "no-record",
        exit_code=1 if case == "refused-dispatch" else 0,
    )
    assert not result.success
    assert result.outcome == "refused"
    assert bool(argv) is (case == "refused-dispatch")
