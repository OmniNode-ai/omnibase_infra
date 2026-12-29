# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-18925 -- ``observe_live`` resubmits after a 503 over a real socket.

The probe's live half is driven against a real local HTTP gateway on
127.0.0.1 (stdlib ``ThreadingHTTPServer`` in a daemon thread, port 0) with
the probe's real HTTP client. Only ``probe._read_terminal`` is patched: it
reads Kafka, not HTTP, and returns the captured healthy terminal.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from scripts.ci import c16_receipt_identity_probe as probe

pytestmark = pytest.mark.integration

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "omn19181"
captured = probe.observations_from_replay(
    json.loads((FIXTURES / "lane_healthy_typed_death.json").read_text(encoding="utf-8"))
)


class Gateway:
    """A loopback gateway plus the traffic it saw."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.posts: dict[str, list[str]] = {"healthy": [], "dying": []}
        self.gets: list[str] = []


def _send(
    handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]
) -> None:
    body = json.dumps(payload).encode()
    handler.send_response(status)
    handler.send_header("content-type", "application/json")
    handler.send_header("content-length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


@contextmanager
def _gateway(refusals: dict[str, int]) -> Iterator[Gateway]:
    """Serve a gateway that refuses each side's first ``refusals[side]`` submits."""
    remaining = dict(refusals)
    gateway = Gateway("")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            side = "healthy" if body["payload"] == probe.HEALTHY_PAYLOAD else "dying"
            gateway.posts[side].append(body["correlation_id"])
            if remaining.get(side, 0) > 0:
                remaining[side] -= 1
                _send(
                    self, 503, {"detail": "authentication is temporarily unavailable"}
                )
                return
            _send(self, 202, {"workflow_id": f"{side}-{len(gateway.posts[side])}"})

        def do_GET(self) -> None:
            gateway.gets.append(self.path)
            workflow_id = self.path.split("/v1/workflows/", 1)[1].split("/", 1)[0]
            side = workflow_id.rsplit("-", 1)[0]
            source = captured.healthy if side == "healthy" else captured.dying
            payload = source.status if self.path.endswith("/status") else source.receipt
            _send(self, 200, dict(payload))

        def log_message(self, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    gateway.url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield gateway
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _run(gateway: Gateway, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(
        probe,
        "_read_terminal",
        lambda topic, correlation_id, *, wait_seconds: captured.healthy_terminal,
    )
    observations = probe.observe_live(
        base_url=gateway.url,
        api_key="test",
        terminal_topic="t",
        budget_seconds=5.0,
        runner_identity="test",
        timeout=5.0,
        poll_seconds=0.0,
    )
    return probe.record_dict(probe.grade(observations), base_url=gateway.url, as_of="y")


def test_503_then_202_resubmits_and_grades_the_admitted_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _gateway({"healthy": 1, "dying": 1}) as gateway:
        record = _run(gateway, monkeypatch)
        assert record["verdict"] == "pass"
        assert len(gateway.posts["healthy"]) == 2
        assert len(gateway.posts["dying"]) == 2
        for side, key in (("healthy", "healthy_attempts"), ("dying", "dying_attempts")):
            rows = record[key]
            assert len(rows) == 2
            assert rows[0]["error"].startswith("submit answered 503: ")
            assert rows[0]["workflow_id"] is None
            assert rows[1]["workflow_id"] == f"{side}-2"
            assert [row["correlation_id"] for row in rows] == gateway.posts[side]
        read_back = {path.split("/")[3] for path in gateway.gets}
        assert read_back == {"healthy-2", "dying-2"}


def test_503_twice_leaves_no_run_to_grade(monkeypatch: pytest.MonkeyPatch) -> None:
    with _gateway({"healthy": 2, "dying": 2}) as gateway:
        record = _run(gateway, monkeypatch)
        assert len(gateway.posts["healthy"]) == 2
        assert len(gateway.posts["dying"]) == 2
        assert record["verdict"] == "fail"
        assert [entry["outcome"] for entry in record["probes"]] == [
            "SKIP",
            "SKIP",
            "SKIP",
        ]
        for key in ("healthy_attempts", "dying_attempts"):
            assert len(record[key]) == 2
            assert all(
                row["error"].startswith("submit answered 503: ") for row in record[key]
            )
        assert gateway.gets == []
