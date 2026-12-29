# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The C16 probe sends a submit answered 503 authentication unavailable once more (OMN-18925).

Run 52326451164 graded all three probes SKIP: the gateway answered the submits
503 ``authentication is temporarily unavailable``, so no run existed to grade.
The probe now sends such a submit once more and records both attempts. A second
503 stays red, and a 503 that names another cause is graded as answered.

The tests drive ``observe_live`` against a fake gateway at the HTTP seam, so the
submit, the observation and the grading are the probe's own.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import threading
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.ci import c16_receipt_identity_probe as probe

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "omn19181"
AUTH_503 = (503, {"detail": "authentication is temporarily unavailable"}, None)


def _captured() -> probe.Observations:
    payload = json.loads(
        (FIXTURES / "lane_healthy_typed_death.json").read_text(encoding="utf-8")
    )
    return probe.observations_from_replay(payload)


class _Gateway:
    """Answers each side's POSTs from a script, then serves the captured runs."""

    def __init__(self, refusals: Mapping[str, list[tuple[Any, ...]]]) -> None:
        self.refusals = {side: list(answers) for side, answers in refusals.items()}
        self.posts: dict[str, list[str]] = {"healthy": [], "dying": []}
        self.captured = _captured()

    def http(
        self, method: str, url: str, *, body: Any = None, **_kwargs: Any
    ) -> tuple[Any, ...]:
        if method == "POST":
            side = "healthy" if body["payload"] == probe.HEALTHY_PAYLOAD else "dying"
            self.posts[side].append(body["correlation_id"])
            if self.refusals.get(side):
                return self.refusals[side].pop(0)
            return 202, {"workflow_id": side}, None
        run = self.captured.healthy if "/healthy/" in url else self.captured.dying
        return 200, run.status if url.endswith("/status") else run.receipt, None


def _observe(monkeypatch: pytest.MonkeyPatch, gateway: _Gateway) -> probe.Observations:
    monkeypatch.setattr(probe, "_http", gateway.http)
    monkeypatch.setattr(
        probe, "_read_terminal", lambda *_a, **_k: _captured().healthy_terminal
    )
    return probe.observe_live(
        base_url="http://gateway.invalid",
        api_key="test",
        terminal_topic="t",
        budget_seconds=1.0,
        runner_identity="test",
        poll_seconds=0.0,
    )


def _written(observations: probe.Observations) -> dict[str, Any]:
    return probe.record_dict(probe.grade(observations), base_url="x", as_of="y")


@pytest.mark.unit
def test_a_503_then_202_is_graded_on_the_second_run_with_both_attempts_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _Gateway({"healthy": [AUTH_503]})
    observations = _observe(monkeypatch, gateway)
    record = _written(observations)

    assert record["verdict"] == "pass"
    assert len(gateway.posts["healthy"]) == 2
    assert len(gateway.posts["dying"]) == 1
    first, second = record["healthy_attempts"]
    assert first["error"].startswith("submit answered 503: ")
    assert first["workflow_id"] is None
    assert first["retry_reason"]
    assert second["workflow_id"] == "healthy"
    assert [first["correlation_id"], second["correlation_id"]] == gateway.posts[
        "healthy"
    ]
    assert observations.healthy_correlation_id == second["correlation_id"]
    assert first["correlation_id"] != second["correlation_id"]


@pytest.mark.unit
def test_every_submit_refused_once_is_sent_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shape of run 52326451164: the healthy and the dying submit both refused."""
    gateway = _Gateway({"healthy": [AUTH_503], "dying": [AUTH_503]})
    record = _written(_observe(monkeypatch, gateway))

    assert record["verdict"] == "pass"
    assert len(gateway.posts["dying"]) == 2
    first, second = record["dying_attempts"]
    assert first["error"].startswith("submit answered 503: ")
    assert second["workflow_id"] == "dying"


@pytest.mark.unit
def test_503_twice_stays_red_after_exactly_two_submits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _Gateway({"healthy": [AUTH_503] * 2, "dying": [AUTH_503] * 2})
    record = _written(_observe(monkeypatch, gateway))

    assert record["verdict"] == "fail"
    assert [p["outcome"] for p in record["probes"]] == ["SKIP", "SKIP", "SKIP"]
    assert len(gateway.posts["healthy"]) == 2
    assert len(gateway.posts["dying"]) == 2
    assert [a["error"][:20] for a in record["healthy_attempts"]] == [
        "submit answered 503:",
        "submit answered 503:",
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "answer",
    [
        (503, {"detail": "rate limiter temporarily unavailable"}, None),
        (503, "upstream connect error", None),
        (401, {"detail": "authentication is temporarily unavailable"}, None),
    ],
)
def test_another_refusal_is_graded_as_answered_and_not_sent_again(
    monkeypatch: pytest.MonkeyPatch, answer: tuple[Any, ...]
) -> None:
    gateway = _Gateway({"healthy": [answer]})
    record = _written(_observe(monkeypatch, gateway))

    assert record["verdict"] == "fail"
    assert len(gateway.posts["healthy"]) == 1
    assert len(record["healthy_attempts"]) == 1


@pytest.mark.unit
@pytest.mark.live_contact(
    "tests/fixtures/omn18925/gateway_submit_auth_unavailable.json"
)
def test_the_recorded_gateway_503_is_the_answer_that_is_sent_again(
    recorded_response: dict[str, Any],
) -> None:
    """The bytes the gateway code answers when it cannot resolve the caller, over a socket."""
    recorded = recorded_response["response"]
    answers = [
        (recorded["status"], recorded["raw"]),
        (202, json.dumps({"workflow_id": "wf-2"})),
    ]

    class _Replay(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["content-length"]))
            status, raw = answers.pop(0)
            self.send_response(status)
            self.send_header("content-type", recorded["content_type"])
            self.send_header("content-length", str(len(raw.encode())))
            self.end_headers()
            self.wfile.write(raw.encode())

        def log_message(self, *_args: object) -> None:
            return None

    server = HTTPServer(("127.0.0.1", 0), _Replay)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        submitted = probe._submit(
            f"http://127.0.0.1:{server.server_port}",
            {"prompt": "p"},
            api_key="k",
            timeout=5.0,
            refusal_pause_seconds=0.0,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert (submitted.submit_status, submitted.workflow_id) == (202, "wf-2")
    assert [r.submit_status for r in submitted.refused] == [503]
    assert answers == []


@pytest.mark.unit
def test_a_run_already_sent_again_is_not_resubmitted_for_a_deploy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One resubmission per run: 503, then a run that stays ``published``."""
    gateway = _Gateway({"healthy": [AUTH_503]})
    reads: list[str] = []
    gateway.captured = probe.Observations(
        probe.RunObservation(202, status={"status": "published"}),
        gateway.captured.healthy_terminal,
        gateway.captured.dying,
    )

    def read_agent(url: str, _timeout: float) -> dict[str, object]:
        reads.append(url)
        return {"health": {"state": "deploying"}}

    monkeypatch.setattr(probe, "_http", gateway.http)
    observations = probe.observe_live(
        base_url="http://gateway.invalid",
        api_key="test",
        terminal_topic="t",
        budget_seconds=0.0,
        runner_identity="test",
        poll_seconds=0.0,
        retry=probe.RetryPolicy(
            "http://agent.invalid", "stability", 0.0, read_agent=read_agent
        ),
    )

    assert len(gateway.posts["healthy"]) == 2
    assert reads == []
    assert probe.grade(observations).verdict == "fail"


def _submit_once(
    monkeypatch: pytest.MonkeyPatch, gateway: _Gateway, **send: Any
) -> Any:
    monkeypatch.setattr(probe, "_http", gateway.http)
    return probe._submit(
        "http://gateway.invalid",
        probe.HEALTHY_PAYLOAD,
        api_key="test",
        timeout=1.0,
        **send,
    )


@pytest.mark.unit
@pytest.mark.parametrize(("pause", "posts"), [(None, 1), (2.5, 2)])
def test_the_second_send_follows_the_pause_and_no_pause_means_no_second_send(
    monkeypatch: pytest.MonkeyPatch, pause: float | None, posts: int
) -> None:
    """The resubmission after a redeploy passes no pause."""
    gateway = _Gateway({"healthy": [AUTH_503]})
    slept: list[float] = []
    monkeypatch.setattr("time.sleep", slept.append)

    _submit_once(monkeypatch, gateway, refusal_pause_seconds=pause)

    assert len(gateway.posts["healthy"]) == posts
    assert slept == ([] if pause is None else [pause])


@pytest.mark.unit
@pytest.mark.parametrize("workflow_id", ["  ", 7])
def test_a_workflow_id_that_is_not_text_is_no_workflow(
    monkeypatch: pytest.MonkeyPatch, workflow_id: object
) -> None:
    gateway = _Gateway({"healthy": [(202, {"workflow_id": workflow_id}, None)]})

    assert _submit_once(monkeypatch, gateway).workflow_id is None


@pytest.mark.unit
def test_the_deploy_check_of_this_change_imports_code_that_exists() -> None:
    """The check runs only against a live runtime, so its import is run here."""
    root = Path(__file__).resolve().parents[2]
    contract = yaml.safe_load((root / "contracts" / "OMN-18925.yaml").read_text())
    (item,) = [
        entry
        for entry in contract["dod_evidence"]
        if entry["id"] == "dod-omn18925-c16-auth-resubmit-deployed"
    ]
    (check,) = item["checks"]
    argv = shlex.split(shlex.split(check["check_value"])[-1])
    assert argv[-3:-1] == ["python", "-c"], argv

    result = subprocess.run(
        [sys.executable, "-c", argv[-1]],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
