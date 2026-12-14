# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""C16 retries the healthy delegation once when a lane redeploy ate its budget (OMN-19181).

Run 49256197500 (2026-12-14T09:37Z) graded R-DELEG-11 and R-DELEG-12 SKIP: the
healthy run was submitted, the runtime restarted for a just-merged commit, and
the workflow sat at ``published`` until the budget ran out. The same delegation
passed 11 minutes later. The probe now reads the lane's deploy agent once more
when the budget is spent with the healthy run non-terminal; a busy agent, or a
finished deploy overlapping the run, is waited out and the healthy delegation is
resubmitted once under a new correlation id.

The negative control matters as much: an agent idle for the whole window leaves
a stuck run RED, with no second submission.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import pytest

from omnibase_infra.handlers.c16_deploy_retry import (
    RetryPolicy,
)
from scripts.ci import c16_receipt_identity_probe as probe

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "omn19181"
T0 = datetime.datetime(2026, 12, 14, 9, 37, 0, tzinfo=datetime.UTC)
STUCK_ERROR = "budget spent before a terminal status"


def _captured() -> probe.Observations:
    payload = json.loads(
        (FIXTURES / "lane_healthy_typed_death.json").read_text(encoding="utf-8")
    )
    return probe.observations_from_replay(payload)


def _idle(completed_at: datetime.datetime) -> dict[str, Any]:
    return {
        "health": {
            "state": "idle",
            "active_job": None,
            "last_result": {
                "settling": False,
                "completed_at": completed_at.isoformat(),
                "runtime_lane": "stability",
            },
        }
    }


def _busy() -> dict[str, Any]:
    return {
        "health": {
            "state": "deploying",
            "active_job": {
                "started_at": T0.isoformat(),
                "runtime_lane": "stability",
            },
            "last_result": None,
        }
    }


class _World:
    """Fake gateway, agent and clocks; records every submission."""

    def __init__(self, agent_reads: list[dict[str, Any] | None], stuck_first: bool):
        self.agent_reads = list(agent_reads)
        self.stuck_first = stuck_first
        self.submits: list[str] = []
        self.observed: list[str] = []
        self.agent_read_count = 0
        self.now = T0
        self.slept = 0.0

    def submit(self, _url: str, payload: Any, **_kw: Any) -> probe._Submitted:
        side = "healthy" if payload == probe.HEALTHY_PAYLOAD else "dying"
        n = len(self.submits)
        self.submits.append(side)
        return probe._Submitted(202, f"{side}-{n}", f"cid-{side}-{n}", None)

    def observe(self, _url: str, sub: probe._Submitted, **_kw: Any) -> Any:
        self.observed.append(sub.workflow_id or "")
        captured = _captured()
        if sub.workflow_id and sub.workflow_id.startswith("dying"):
            return captured.dying
        if self.stuck_first and sub.workflow_id == "healthy-0":
            self.now += datetime.timedelta(seconds=240)
            return probe.RunObservation(
                202, status={"status": "published"}, error=STUCK_ERROR
            )
        return captured.healthy

    def read_agent(self, _url: str, _timeout: float) -> dict[str, Any] | None:
        self.agent_read_count += 1
        if len(self.agent_reads) > 1:
            return self.agent_reads.pop(0)
        return self.agent_reads[0]

    def sleep(self, seconds: float) -> None:
        self.slept += seconds
        self.now += datetime.timedelta(seconds=seconds)

    def policy(self, wait_seconds: float = 2400.0) -> RetryPolicy:
        return RetryPolicy(
            agent_url="http://agent.invalid:1",
            lane="stability",
            wait_seconds=wait_seconds,
            poll_seconds=15.0,
            read_agent=self.read_agent,
            now=lambda: self.now,
            sleep=self.sleep,
        )

    def run(self, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> probe.Observations:
        monkeypatch.setattr(probe, "_submit", self.submit)
        monkeypatch.setattr(probe, "_observe_run", self.observe)
        monkeypatch.setattr(
            probe,
            "_read_terminal",
            lambda *_a, **_k: _captured().healthy_terminal,
        )
        return probe.observe_live(
            base_url="http://gateway.invalid",
            api_key="test",
            terminal_topic="t",
            budget_seconds=1.0,
            runner_identity="test",
            **kw,
        )


@pytest.mark.unit
def test_a_deploy_that_settled_inside_the_window_gets_one_resubmission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_busy(), _busy(), _idle(T0 + datetime.timedelta(seconds=40))], True)
    obs = world.run(monkeypatch, retry=world.policy())
    assert world.submits == ["healthy", "dying", "healthy"]
    assert obs.healthy_correlation_id == "cid-healthy-2"
    assert [a["correlation_id"] for a in obs.healthy_attempts] == [
        "cid-healthy-0",
        "cid-healthy-2",
    ]
    assert obs.healthy_attempts[0]["error"] == STUCK_ERROR
    assert obs.healthy_attempts[0]["retry_reason"]
    assert obs.healthy_attempts[1]["error"] is None
    record = probe.grade(obs)
    assert record.verdict == "pass"
    written = probe.record_dict(record, base_url="x", as_of="y")
    assert [a["correlation_id"] for a in written["healthy_attempts"]] == [
        "cid-healthy-0",
        "cid-healthy-2",
    ]


@pytest.mark.unit
def test_a_deploy_finished_after_submission_is_an_overlap_even_when_idle_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_idle(T0 + datetime.timedelta(seconds=5))], True)
    world.run(monkeypatch, retry=world.policy())
    assert world.submits == ["healthy", "dying", "healthy"]


@pytest.mark.unit
def test_negative_control_idle_agent_for_the_whole_window_stays_red_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_idle(T0 - datetime.timedelta(hours=2))], True)
    obs = world.run(monkeypatch, retry=world.policy())
    assert world.submits == ["healthy", "dying"]
    assert len(obs.healthy_attempts) == 1
    assert obs.healthy_attempts[0]["retry_reason"] == ""
    record = probe.grade(obs)
    outcomes = {r.probe: r.outcome for r in record.results}
    assert outcomes["R-DELEG-11"] == "SKIP"
    assert outcomes["R-DELEG-12"] == "SKIP"
    assert record.verdict == "fail"
    assert record.exit_code == probe.EXIT_FINDINGS


@pytest.mark.unit
def test_a_deploy_that_never_settles_inside_the_budget_is_red_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_busy()], True)
    obs = world.run(monkeypatch, retry=world.policy(wait_seconds=60.0))
    assert world.submits == ["healthy", "dying"]
    assert probe.grade(obs).verdict == "fail"
    assert world.slept <= 60.0


@pytest.mark.unit
def test_an_unreadable_agent_is_never_evidence_of_a_deploy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([None], True)
    obs = world.run(monkeypatch, retry=world.policy())
    assert world.submits == ["healthy", "dying"]
    assert probe.grade(obs).verdict == "fail"


@pytest.mark.unit
def test_a_second_stuck_run_is_graded_as_is_and_never_retried_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_idle(T0 + datetime.timedelta(seconds=5))], True)
    original = world.observe

    def always_stuck(url: str, sub: probe._Submitted, **kw: Any) -> Any:
        if sub.workflow_id and sub.workflow_id.startswith("healthy"):
            return probe.RunObservation(
                202, status={"status": "published"}, error=STUCK_ERROR
            )
        return original(url, sub, **kw)

    monkeypatch.setattr(world, "observe", always_stuck)
    obs = world.run(monkeypatch, retry=world.policy())
    assert world.submits == ["healthy", "dying", "healthy"]
    assert probe.grade(obs).verdict == "fail"


@pytest.mark.unit
def test_a_terminal_healthy_run_never_reads_the_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_busy()], False)
    world.run(monkeypatch, retry=world.policy())
    assert world.agent_read_count == 0
    assert world.submits == ["healthy", "dying"]


@pytest.mark.unit
def test_a_job_for_another_lane_is_not_this_lanes_deploy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = _busy()
    other["health"]["active_job"]["runtime_lane"] = "dev"
    world = _World([other], True)
    world.run(monkeypatch, retry=world.policy())
    assert world.submits == ["healthy", "dying"]


@pytest.mark.unit
def test_without_a_retry_policy_nothing_is_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_busy()], True)
    obs = world.run(monkeypatch)
    assert world.submits == ["healthy", "dying"]
    assert len(obs.healthy_attempts) == 1


@pytest.mark.unit
@pytest.mark.live_contact("tests/fixtures/omn19181/deploy_agent_health_recorded.json")
def test_the_recorded_agent_health_reads_through_the_retry_decision(
    recorded_response: dict[str, Any],
) -> None:
    """The decision reads the real /health shape: an idle agent whose last deploy
    finished before the submission is not a deploy, and one finished after is."""
    from omnibase_infra.handlers.c16_deploy_retry import (
        busy_reason,
        finished_reason,
    )

    snapshot = {"health": recorded_response["health"]}
    last = snapshot["health"]["last_result"]
    finished = datetime.datetime.fromisoformat(last["completed_at"])
    lane = last["runtime_lane"]
    assert busy_reason(snapshot, lane) is None
    after = finished + datetime.timedelta(seconds=1)
    assert finished_reason(snapshot, lane, after) is None
    before = finished - datetime.timedelta(seconds=1)
    assert finished_reason(snapshot, lane, before) == (
        f"deploy finished at {last['completed_at']}"
    )
    assert finished_reason(snapshot, "another-lane", before) is None


@pytest.mark.unit
@pytest.mark.parametrize("status", [200, 503])
def test_the_agent_reader_takes_the_health_body_on_any_status(status: int) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from omnibase_infra.handlers.c16_deploy_retry import (
        read_deploy_agent,
    )

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps({"state": "deploying"}).encode()
            self.send_response(status if self.path == "/health" else 404)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            return None

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        assert read_deploy_agent(url, 5.0) == {"health": {"state": "deploying"}}
        assert read_deploy_agent("ftp://x", 1.0) is None
    finally:
        server.shutdown()
    assert read_deploy_agent(url, 1.0) is None
