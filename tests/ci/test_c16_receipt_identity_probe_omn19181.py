# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Offline grading tests for the C16 receipt-identity producer (OMN-19181).

Every test here runs against RECORDED observations under
``tests/fixtures/omn19181/`` -- captured read-only from the .201 dev lane's
gateway rows and the orchestrator's bus terminal, provenance in each file -- and performs no
network or database I/O, so the verdict is falsifiable on a laptop and in CI
rather than only on the lab.

The three captured fixtures are real: a completed canary run with a typed dead
run (PASS), a run that died on a provider 429 with NO class or code, and a run
still reading ``published`` two days after submission. The remaining cases are
single-field mutations of the passing capture, each named for the one thing it
changes, so a red here always points at one clause.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from omnibase_infra.handlers import c16_gateway_http as gateway_http
from scripts.ci import c16_receipt_identity_probe as probe

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "omn19181"
CAPTURED = (
    "lane_healthy_typed_death.json",
    "lane_dead_run_untyped_cause.json",
    "lane_dead_run_never_terminal.json",
)


def _load(name: str = "lane_healthy_typed_death.json") -> dict[str, Any]:
    payload = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _outcomes(payload: dict[str, Any]) -> dict[str, str]:
    record = probe.grade(probe.observations_from_replay(payload))
    return {r.probe: r.outcome for r in record.results}


@pytest.mark.unit
def test_the_three_probes_are_the_criterions_own_and_all_are_graded() -> None:
    assert probe.PROBES == ("R-DELEG-11", "R-DELEG-12", "R-DELEG-26")
    record = probe.grade(probe.observations_from_replay(_load()))
    assert tuple(r.probe for r in record.results) == probe.PROBES


@pytest.mark.unit
@pytest.mark.parametrize("name", CAPTURED)
def test_each_captured_lane_record_grades_as_its_provenance_says(name: str) -> None:
    payload = _load(name)
    assert _outcomes(payload) == payload["expected"]


@pytest.mark.unit
def test_healthy_lane_data_can_pass_and_exits_zero() -> None:
    """The control: a check that cannot pass is worse than one that cannot fail."""
    record = probe.grade(probe.observations_from_replay(_load()))
    assert record.verdict == "pass"
    assert record.exit_code == probe.EXIT_OK


@pytest.mark.unit
def test_skip_skip_pass_is_red_and_never_a_pass() -> None:
    """AC4's falsifier: two probes whose subject never materialised, one PASS."""
    payload = _load()
    healthy = payload["observations"]["healthy"]
    healthy["receipt"] = None
    healthy["status"] = {"status": "published"}
    healthy["error"] = "budget spent before a terminal status"
    record = probe.grade(probe.observations_from_replay(payload))
    outcomes = {r.probe: r.outcome for r in record.results}
    assert outcomes == {
        "R-DELEG-11": "SKIP",
        "R-DELEG-12": "SKIP",
        "R-DELEG-26": "PASS",
    }
    assert record.verdict == "fail"
    assert record.exit_code == probe.EXIT_FINDINGS


@pytest.mark.unit
@pytest.mark.parametrize(
    ("side", "key", "value"),
    [
        # `route` is presence-checked only: the bus terminal carries a backend
        # UUID, not a route NAME, so there is nothing independent to compare
        # it with. Pinned below so that limit cannot quietly become a claim.
        ("receipt", "provider", "gemini"),
        ("receipt", "terminal_model_used", "claude-opus-4-6"),
    ],
)
def test_a_receipt_naming_a_route_the_bus_terminal_does_not_show_fails(
    side: str, key: str, value: str
) -> None:
    payload = _load()
    payload["observations"]["healthy"][side][key] = value
    result = probe.grade(probe.observations_from_replay(payload)).results[1]
    assert result.probe == "R-DELEG-12"
    assert result.outcome == "FAIL"
    assert any(repr(value) in reason for reason in result.reasons)


@pytest.mark.unit
def test_a_receipt_with_no_route_fails_even_when_provider_and_model_agree() -> None:
    payload = _load()
    payload["observations"]["healthy"]["receipt"]["route"] = None
    assert _outcomes(payload)["R-DELEG-12"] == "FAIL"


@pytest.mark.unit
def test_two_blank_providers_are_not_an_identity() -> None:
    payload = _load()
    payload["observations"]["healthy"]["receipt"]["provider"] = None
    payload["observations"]["healthy_terminal"]["payload"]["provider"] = None
    assert _outcomes(payload)["R-DELEG-12"] == "FAIL"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("provider", "gemini"),
        ("model_name", "gemini-2.5-flash"),
        ("status", "failed"),
    ],
)
def test_each_bus_observation_is_compared_not_just_one(key: str, value: str) -> None:
    payload = _load()
    payload["observations"]["healthy_terminal"]["payload"][key] = value
    assert _outcomes(payload)["R-DELEG-12"] == "FAIL"


@pytest.mark.unit
def test_the_accepted_attempt_is_the_one_compared_not_the_first() -> None:
    """A re-route answers from its accepted attempt, never an abandoned one."""
    payload = _load()
    attempts = payload["observations"]["healthy_terminal"]["payload"]["attempts"]
    assert [a["acceptance_decision"] for a in attempts] == ["climb", "accept"]
    attempts[0]["model_id"] = "gemini-2.5-flash"
    assert _outcomes(payload)["R-DELEG-12"] == "PASS"
    attempts[1]["model_id"] = "gemini-2.5-flash"
    assert _outcomes(payload)["R-DELEG-12"] == "FAIL"


@pytest.mark.unit
def test_an_absent_terminal_fails_and_an_unreadable_bus_skips() -> None:
    payload = _load()
    payload["observations"]["healthy_terminal"]["payload"] = None
    assert _outcomes(payload)["R-DELEG-12"] == "FAIL"
    payload = _load()
    payload["observations"]["healthy_terminal"]["error"] = (
        "consumer start failed: KafkaConnectionError"
    )
    assert _outcomes(payload)["R-DELEG-12"] == "SKIP"


@pytest.mark.unit
@pytest.mark.parametrize("passed", [None, "skipped", 1])
def test_a_rule_without_a_boolean_verdict_on_a_completed_run_fails(passed: Any) -> None:
    payload = _load()
    payload["observations"]["healthy"]["receipt"]["rule_evaluations"][0]["passed"] = (
        passed
    )
    assert _outcomes(payload)["R-DELEG-11"] == "FAIL"


@pytest.mark.unit
def test_a_completed_run_with_no_evaluated_rule_fails() -> None:
    payload = _load()
    payload["observations"]["healthy"]["receipt"]["rule_evaluations"] = []
    assert _outcomes(payload)["R-DELEG-11"] == "FAIL"


@pytest.mark.unit
def test_a_failed_blocking_rule_on_a_completed_run_fails() -> None:
    payload = _load()
    payload["observations"]["healthy"]["receipt"]["rule_evaluations"][0]["passed"] = (
        False
    )
    assert _outcomes(payload)["R-DELEG-11"] == "FAIL"


@pytest.mark.unit
@pytest.mark.parametrize("surface", ["status", "receipt"])
def test_a_dying_run_that_reports_success_fails(surface: str) -> None:
    payload = _load()
    payload["observations"]["dying"][surface]["status"] = "completed"
    assert _outcomes(payload)["R-DELEG-11"] == "FAIL"


@pytest.mark.unit
def test_a_dying_submission_refused_at_ingress_skips_and_is_red() -> None:
    payload = _load()
    dying = payload["observations"]["dying"]
    dying.update(
        submit_status=400, status=None, receipt=None, error="submit answered 400"
    )
    record = probe.grade(probe.observations_from_replay(payload))
    assert {r.probe: r.outcome for r in record.results}["R-DELEG-26"] == "SKIP"
    assert record.exit_code == probe.EXIT_FINDINGS


@pytest.mark.unit
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("terminal_failure_class", "provider said no"),
        ("terminal_failure_code", "required_bar_missing"),
    ],
)
def test_a_cause_outside_the_typed_grammar_fails(key: str, value: str) -> None:
    payload = _load()
    payload["observations"]["dying"]["receipt"][key] = value
    payload["observations"]["dying"]["status"][key] = value
    assert _outcomes(payload)["R-DELEG-26"] == "FAIL"


@pytest.mark.unit
def test_status_and_receipt_disagreeing_on_the_cause_fails() -> None:
    payload = _load()
    payload["observations"]["dying"]["status"]["terminal_failure_code"] = None
    assert _outcomes(payload)["R-DELEG-26"] == "FAIL"


@pytest.mark.unit
def test_the_dying_run_differs_from_the_healthy_one_only_in_task_class() -> None:
    diff = {
        key
        for key in probe.HEALTHY_PAYLOAD
        if probe.HEALTHY_PAYLOAD[key] != probe.DYING_PAYLOAD[key]
    }
    assert diff == {"task_type"}
    assert set(probe.HEALTHY_PAYLOAD) == set(probe.DYING_PAYLOAD)


@pytest.mark.unit
def test_the_header_form_is_pinned() -> None:
    assert gateway_http.HEADER_NAME == "x-api-key"


@pytest.mark.unit
def test_the_record_carries_no_credential_tenant_or_endpoint(tmp_path: Path) -> None:
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps(_load()), encoding="utf-8")
    out = tmp_path / "record.json"
    assert probe.main(["--replay", str(replay), "--record", str(out)]) == probe.EXIT_OK
    text = out.read_text(encoding="utf-8")
    record = json.loads(text)
    assert record["criterion"] == "C16"
    assert [p["probe"] for p in record["probes"]] == list(probe.PROBES)
    for forbidden in ("tenant_id", "endpoint_url", "api_key", "prompt"):
        assert forbidden not in text


@pytest.mark.unit
def test_a_missing_secret_is_an_input_failure_and_still_writes_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OMN19181_TEST_UNSET", raising=False)
    out = tmp_path / "record.json"
    code = probe.main(
        [
            "--base-url",
            "http://127.0.0.1:9",
            "--credential-env",
            "OMN19181_TEST_UNSET",
            "--terminal-topic",
            "unused-because-the-credential-is-refused-first",
            "--runner-identity",
            "test",
            "--record",
            str(out),
        ]
    )
    assert code == probe.EXIT_INPUT
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"] == "could_not_run"


@pytest.mark.unit
def test_route_is_presence_checked_only_and_says_so() -> None:
    """The honest limit: a different route NAME with matching provider/model passes."""
    payload = _load()
    payload["observations"]["healthy"]["receipt"]["route"] = "cloud-gemini-pro"
    assert _outcomes(payload)["R-DELEG-12"] == "PASS"
    assert "no route NAME to\n                compare it with" in (probe.__doc__ or "")


@pytest.mark.unit
def test_the_healthy_correlation_id_survives_live_observation_and_recording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = probe.observations_from_replay(_load())

    def submit(_base_url: str, payload: Any, **_kwargs: Any) -> probe._Submitted:
        side = "healthy" if payload == probe.HEALTHY_PAYLOAD else "dying"
        return probe._Submitted(202, side, f"cid-{side}", None)

    def observe_run(
        _base_url: str, submitted: probe._Submitted, **_kwargs: Any
    ) -> probe.RunObservation:
        return (
            captured.healthy if submitted.workflow_id == "healthy" else captured.dying
        )

    def read_terminal(
        topic: str, correlation_id: str, **_kwargs: Any
    ) -> probe.TerminalObservation:
        assert topic == "terminal-topic"
        assert correlation_id == "cid-healthy"
        return captured.healthy_terminal

    monkeypatch.setattr(probe, "_submit", submit)
    monkeypatch.setattr(probe, "_observe_run", observe_run)
    monkeypatch.setattr(probe, "_read_terminal", read_terminal)
    observations = probe.observe_live(
        base_url="http://gateway.invalid",
        api_key="test",
        terminal_topic="terminal-topic",
        budget_seconds=2.0,
        runner_identity="test",
    )
    assert observations.healthy_correlation_id == "cid-healthy"
    record = probe.record_dict(
        probe.grade(observations), base_url="<replay>", as_of="2026-10-02T00:00:00Z"
    )
    assert record["healthy_correlation_id"] == "cid-healthy"


@pytest.mark.unit
def test_the_terminal_is_read_under_the_correlation_id_the_gateway_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-26566: the gateway scopes a caller's number by tenant before it reaches
    the bus, so the terminal carries the id the gateway's own receipt reports, never
    the one the probe submitted. Reading the submitted one finds no terminal."""
    captured = probe.observations_from_replay(_load())
    wire = {"correlation_id": "cid-wire-healthy"}

    def submit(_base_url: str, payload: Any, **_kwargs: Any) -> probe._Submitted:
        side = "healthy" if payload == probe.HEALTHY_PAYLOAD else "dying"
        return probe._Submitted(202, side, f"cid-{side}", None)

    def observe_run(
        _base_url: str, submitted: probe._Submitted, **_kwargs: Any
    ) -> probe.RunObservation:
        if submitted.workflow_id != "healthy":
            return captured.dying
        return probe.RunObservation(
            captured.healthy.submit_status,
            status={**(captured.healthy.status or {}), **wire},
            receipt={**(captured.healthy.receipt or {}), **wire},
        )

    read: list[str] = []

    def read_terminal(
        _topic: str, correlation_id: str, **_kwargs: Any
    ) -> probe.TerminalObservation:
        read.append(correlation_id)
        return captured.healthy_terminal

    monkeypatch.setattr(probe, "_submit", submit)
    monkeypatch.setattr(probe, "_observe_run", observe_run)
    monkeypatch.setattr(probe, "_read_terminal", read_terminal)
    observations = probe.observe_live(
        base_url="http://gateway.invalid",
        api_key="test",
        terminal_topic="terminal-topic",
        budget_seconds=2.0,
        runner_identity="test",
    )
    assert read == ["cid-wire-healthy"]
    # The record still names the number the probe itself submitted.
    assert observations.healthy_correlation_id == "cid-healthy"


@pytest.mark.unit
def test_replay_healthy_correlation_id_is_optional_and_must_be_a_string() -> None:
    payload = _load()
    assert "healthy_correlation_id" not in payload["observations"]
    assert probe.observations_from_replay(payload).healthy_correlation_id == ""
    payload["observations"]["healthy_correlation_id"] = "cid-healthy"
    observations = probe.observations_from_replay(payload)
    assert observations.healthy_correlation_id == "cid-healthy"
    record = probe.record_dict(
        probe.grade(observations), base_url="<replay>", as_of="2026-10-02T00:00:00Z"
    )
    assert record["healthy_correlation_id"] == "cid-healthy"
    payload["observations"]["healthy_correlation_id"] = 123
    with pytest.raises(probe.ProbeInputError):
        probe.observations_from_replay(payload)


class _FakeRecord:
    def __init__(self, value: bytes) -> None:
        self.value = value


class _FakeConsumer:
    """Stands in for AIOKafkaConsumer: one partition, a scripted fetch."""

    batches: list[list[bytes]] = []
    end = 0

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self._position = 0
        self._batches = list(type(self).batches)

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def assignment(self) -> set[str]:
        return {"p0"}

    async def end_offsets(self, parts: list[str]) -> dict[str, int]:
        return {p: type(self).end for p in parts}

    async def beginning_offsets(self, parts: list[str]) -> dict[str, int]:
        return dict.fromkeys(parts, 0)

    def seek(self, _part: str, offset: int) -> None:
        self._position = offset

    async def position(self, _part: str) -> int:
        return self._position

    async def getmany(self, **_kwargs: Any) -> dict[str, list[_FakeRecord]]:
        if not self._batches:
            return {}
        batch = self._batches.pop(0)
        self._position += len(batch)
        return {"p0": [_FakeRecord(v) for v in batch]}


def _scan(
    monkeypatch: pytest.MonkeyPatch,
    batches: list[list[bytes]],
    end: int,
    wait_seconds: float = 2.0,
) -> probe.TerminalObservation:
    import asyncio
    import sys
    import types

    # The probe imports omnibase_infra.event_bus on first use, and that package
    # imports aiokafka.abc, which the stub below is not a package for. Import it
    # first so this file passes on its own, not only after another test has.
    import omnibase_infra.event_bus.kafka_auth

    _FakeConsumer.batches = batches
    _FakeConsumer.end = end
    fake = types.ModuleType("aiokafka")
    fake.AIOKafkaConsumer = _FakeConsumer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aiokafka", fake)
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "broker.invalid:9092")
    return asyncio.run(
        probe._scan_terminal(
            "terminal-topic", "cid-1", wait_seconds=wait_seconds, max_records=100
        )
    )


@pytest.mark.unit
def test_absent_terminal_is_established_only_after_the_window_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = json.dumps({"payload": {"correlation_id": "cid-2"}}).encode()
    started = time.monotonic()
    seen = _scan(monkeypatch, [[other, other]], end=2, wait_seconds=0.3)
    elapsed = time.monotonic() - started
    assert seen.error is None
    assert seen.payload is None
    payload = _load()
    payload["observations"]["healthy_terminal"] = {"payload": None, "error": seen.error}
    assert _outcomes(payload)["R-DELEG-12"] == "FAIL"
    assert elapsed >= 0.3


@pytest.mark.unit
def test_a_late_terminal_after_the_watermark_is_found_inside_the_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = json.dumps({"payload": {"correlation_id": "cid-2"}}).encode()
    mine = {"correlation_id": "cid-1", "provider": "local"}
    mine_bytes = json.dumps({"payload": mine}).encode()
    seen = _scan(
        monkeypatch, [[other, other], [], [mine_bytes]], end=2, wait_seconds=2.0
    )
    assert seen.payload == mine


@pytest.mark.unit
def test_a_scan_that_runs_out_of_window_is_unobserved_not_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run 35787593146: a slow broker must grade SKIP, never FAIL."""
    seen = _scan(monkeypatch, [], end=5)
    assert seen.payload is None
    assert seen.error is not None and "did not reach the end" in seen.error
    payload = _load()
    payload["observations"]["healthy_terminal"] = {"payload": None, "error": seen.error}
    assert _outcomes(payload)["R-DELEG-12"] == "SKIP"


@pytest.mark.unit
def test_a_scan_that_finds_the_terminal_returns_its_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mine = json.dumps({"payload": {"correlation_id": "cid-1", "provider": "local"}})
    seen = _scan(monkeypatch, [[mine.encode()]], end=1)
    assert seen.payload == {"correlation_id": "cid-1", "provider": "local"}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (
            503,
            {"detail": "rate limiter temporarily unavailable"},
            "submit answered 503: {'detail': 'rate limiter temporarily unavailable'}",
        ),
        (503, "upstream connect error", "submit answered 503: upstream connect error"),
        (503, "", "submit answered 503: no body"),
        (503, "x" * 500, "submit answered 503: " + "x" * 200),
    ],
)
def test_a_refused_submission_records_the_gateway_detail_not_only_the_status(
    monkeypatch: pytest.MonkeyPatch, status: int, body: Any, expected: str
) -> None:
    monkeypatch.setattr(probe, "_http", lambda *a, **k: (status, body, None))
    submitted = probe._submit("http://lane", {"prompt": "p"}, api_key="k", timeout=1.0)
    assert submitted.submit_status == status
    assert submitted.error == expected


@pytest.mark.unit
def test_an_accepted_submission_carries_no_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        probe, "_http", lambda *a, **k: (202, {"workflow_id": "wf-1"}, None)
    )
    submitted = probe._submit("http://lane", {"prompt": "p"}, api_key="k", timeout=1.0)
    assert (submitted.workflow_id, submitted.error) == ("wf-1", None)


@pytest.mark.unit
def test_a_submit_that_times_out_is_resent_under_the_same_correlation_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-27952: the stability gateway answered 20 s late while it still admitted the run.

    Run 50500583146 graded R-DELEG-11 and R-DELEG-12 SKIP on ``TimeoutError`` although the
    lane's gateway_workflows row for the healthy run was admitted at 14:49:21 and completed
    at 14:50:09: the answer left the runtime after the probe's 20 s read timeout. The gateway
    recovers a repeat (tenant, correlation_id) to the same workflow, so the probe repeats it.
    """
    bodies: list[Any] = []
    answers: list[tuple[int | None, Any, str | None]] = [
        (None, None, "TimeoutError"),
        (202, {"workflow_id": "wf-1"}, None),
    ]

    def http(
        _method: str, _url: str, *, body: Any = None, **_kwargs: Any
    ) -> tuple[int | None, Any, str | None]:
        bodies.append(body)
        return answers.pop(0)

    monkeypatch.setattr(probe, "_http", http)
    submitted = probe._submit("http://lane", {"prompt": "p"}, api_key="k", timeout=1.0)
    assert (submitted.workflow_id, submitted.error) == ("wf-1", None)
    assert submitted.resent is True
    assert len(bodies) == 2
    assert bodies[0] == bodies[1]
    assert bodies[0]["correlation_id"] == submitted.correlation_id


@pytest.mark.unit
def test_a_submit_that_never_answers_is_sent_twice_and_no_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def http(
        _method: str, _url: str, **_kwargs: Any
    ) -> tuple[int | None, Any, str | None]:
        calls.append("post")
        return None, None, "TimeoutError"

    monkeypatch.setattr(probe, "_http", http)
    submitted = probe._submit("http://lane", {"prompt": "p"}, api_key="k", timeout=1.0)
    assert len(calls) == 2
    assert submitted.resent is True
    assert submitted.workflow_id is None
    assert submitted.error == "TimeoutError"


@pytest.mark.unit
def test_a_gateway_refusal_is_not_resent(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def http(
        _method: str, _url: str, **_kwargs: Any
    ) -> tuple[int | None, Any, str | None]:
        calls.append("post")
        return 500, "Internal Server Error", None

    monkeypatch.setattr(probe, "_http", http)
    submitted = probe._submit("http://lane", {"prompt": "p"}, api_key="k", timeout=1.0)
    assert calls == ["post"]
    assert submitted.resent is False
    assert submitted.error == "submit answered 500: Internal Server Error"


@pytest.mark.unit
def test_the_record_names_whether_the_submit_was_resent() -> None:
    submitted = probe._Submitted(202, "wf-1", "cid", None, resent=True)
    attempt = probe._attempt(submitted, probe.RunObservation(202), "")
    assert attempt["submit_resent"] is True


def _replay_once(status: int, body: Any) -> tuple[HTTPServer, str]:
    """A loopback server that answers one request with the recorded bytes."""
    raw = json.dumps(body).encode("utf-8")

    class _Replay(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args: Any) -> None:
            return None

    server = HTTPServer(("127.0.0.1", 0), _Replay)
    threading.Thread(target=server.handle_request, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


@pytest.mark.unit
@pytest.mark.live_contact(
    "tests/ci/fixtures/ci_live_contact/c16_stability_gateway_refusal_omn26122.json"
)
@pytest.mark.parametrize("capture", ["no_key", "made_up_key"])
def test_the_recorded_gateway_refusal_reaches_the_probe_record(
    recorded_response: dict[str, Any], capture: str
) -> None:
    """The stability ingress's real refusal bodies (2026-11-23) are kept, not dropped."""
    recorded = recorded_response["response"][capture]
    server, url = _replay_once(recorded["status"], recorded["body"])
    try:
        submitted = probe._submit(url, {"prompt": "p"}, api_key="k", timeout=5.0)
    finally:
        server.server_close()
    assert submitted.submit_status == recorded["status"]
    assert submitted.error is not None
    assert recorded["body"]["code"] in submitted.error


@pytest.mark.unit
def test_a_failed_healthy_run_records_its_receipt_failure_class_and_code() -> None:
    """OMN-26566 AC1: a red C16 must name why the healthy run failed.

    The dying arm already records its typed cause; the healthy arm dropped it,
    so a failed healthy receipt read only ``status='failed'`` and the stage that
    refused stayed unmeasured.
    """
    payload = _load()
    healthy = payload["observations"]["healthy"]
    healthy["receipt"] = {
        "status": "failed",
        "terminal_failure_class": "PublisherMalformedError",
        "terminal_failure_code": "ONEX_CORE_345_ENVELOPE_VALIDATION_FAILED",
    }
    healthy["status"] = {"status": "failed"}
    record = probe.grade(probe.observations_from_replay(payload))
    by_probe = {r.probe: r for r in record.results}
    for name in ("R-DELEG-11", "R-DELEG-12"):
        result = by_probe[name]
        assert result.outcome == "SKIP"
        assert (
            result.evidence["healthy.terminal_failure_class"]
            == "PublisherMalformedError"
        )
        assert (
            result.evidence["healthy.terminal_failure_code"]
            == "ONEX_CORE_345_ENVELOPE_VALIDATION_FAILED"
        )
    assert record.verdict == "fail"


def _identity_evidence(tmp_path: Path, receipt_extra: dict[str, Any]) -> dict[str, Any]:
    """The R-DELEG-12 evidence of the record artifact ``main`` writes."""
    payload = _load()
    payload["observations"]["healthy"]["receipt"] |= receipt_extra
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps(payload), encoding="utf-8")
    record = tmp_path / "record.json"
    probe.main(["--replay", str(replay), "--record", str(record)])
    probes = json.loads(record.read_text(encoding="utf-8"))["probes"]
    return next(p["evidence"] for p in probes if p["probe"] == "R-DELEG-12")


@pytest.mark.unit
def test_the_artifact_records_the_receipt_cost_and_its_source_beside_the_route(
    tmp_path: Path,
) -> None:
    # OMN-27508 AC7: a measured zero is a value, not an absence.
    evidence = _identity_evidence(
        tmp_path, {"cost_usd": 0.0, "cost_measurement_source": "free_local"}
    )
    assert "receipt.route" in evidence
    assert evidence["receipt.cost_usd"] == 0.0
    assert evidence["receipt.cost_measurement_source"] == "free_local"
    assert "receipt.cost_note" not in evidence


@pytest.mark.unit
def test_a_receipt_with_a_cost_and_no_source_records_the_source_as_null(
    tmp_path: Path,
) -> None:
    evidence = _identity_evidence(tmp_path, {"cost_usd": 0.25})
    assert evidence["receipt.cost_usd"] == 0.25
    assert evidence["receipt.cost_measurement_source"] is None
    assert "receipt.cost_note" not in evidence


@pytest.mark.unit
def test_a_receipt_with_neither_cost_nor_source_says_so_in_the_artifact(
    tmp_path: Path,
) -> None:
    evidence = _identity_evidence(tmp_path, {})
    assert evidence["receipt.cost_usd"] is None
    assert evidence["receipt.cost_measurement_source"] is None
    assert evidence["receipt.cost_note"] == (
        "the receipt carries neither cost_usd nor cost_measurement_source"
    )


@pytest.mark.unit
def test_a_failed_healthy_receipt_still_records_its_cost(tmp_path: Path) -> None:
    evidence = _identity_evidence(tmp_path, {"status": "failed", "cost_usd": 0.5})
    assert evidence["receipt.cost_usd"] == 0.5


@pytest.mark.unit
def test_the_healthy_prompt_names_no_probe_and_leaves_room() -> None:
    # OMN-27508: a prompt that names itself an automated probe, capped at 32
    # tokens, was truncated then refused by the BYOK model, so the healthy run
    # ended failed (ambiguous_unmarked_deliverable) on a healthy runtime.
    prompt = str(probe.HEALTHY_PAYLOAD["prompt"]).lower()
    assert "automated" not in prompt
    assert "probe" not in prompt
    assert "### answer" in prompt
    assert int(probe.HEALTHY_PAYLOAD["max_tokens"]) >= 256


def test_probe_prompt_evidence_binds_a_declared_criterion() -> None:
    """dod-verify refuses an item with no ``binds_ac`` ("zero bound checks"): bind the declared AC4."""
    import pathlib

    import yaml

    contract = (
        pathlib.Path(__file__).resolve().parents[2] / "contracts" / "OMN-27508.yaml"
    )
    document = yaml.safe_load(contract.read_text(encoding="utf-8"))
    declared = {
        acceptance["id"]
        for requirement in document["requirements"]
        for acceptance in requirement["acceptance"]
    }
    assert "AC4" in declared
    assert "AC5" in declared
    assert "AC7" in declared
    assert document["delivers"] == ["AC7"]
    items = {item["id"]: item for item in document["dod_evidence"]}
    assert items["dod-omn27508-credential-by-reference"]["binds_ac"] == ["AC5"]
    assert items["dod-omn27508-healthy-prompt"]["binds_ac"] == ["AC4"]
    assert items["dod-omn27508-receipt-cost"]["binds_ac"] == ["AC7"]


_STORE_IDENTITY = (
    "INFISICAL_ADDR=http://store.invalid\n"
    "INFISICAL_PROJECT_ID=p\n"
    "INFISICAL_ENVIRONMENT_SLUG=dev\n"
    "INFISICAL_CLIENT_ID=c\n"
    "INFISICAL_CLIENT_SECRET=s\n"
)
_SECRET_VALUE = "SENTINEL-NOT-A-REAL-VALUE"


def _live_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--base-url",
        "http://127.0.0.1:9",
        "--credential-env",
        "OMN27508_TEST_UNSET",
        "--terminal-topic",
        "unused",
        "--runner-identity",
        "test",
        "--record",
        str(tmp_path / "record.json"),
        *extra,
    ]


@pytest.mark.unit
def test_an_unset_credential_is_read_from_the_dev_store_by_key_and_never_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from omnibase_infra.handlers import c16_credential_store as store

    monkeypatch.delenv("OMN27508_TEST_UNSET", raising=False)
    (tmp_path / ".omnibase").mkdir()
    (tmp_path / ".omnibase" / ".env").write_text(_STORE_IDENTITY, encoding="utf-8")
    seen: dict[str, Any] = {}

    def fake_read(
        identity: Any, requests: Any, folder: str, timeout: float
    ) -> dict[str, str]:
        seen.update(identity=dict(identity), requests=dict(requests), folder=folder)
        return dict.fromkeys(requests, _SECRET_VALUE)

    monkeypatch.setattr(store, "read_host_store", fake_read)
    seen_key: dict[str, str] = {}

    def stop(**kwargs: Any) -> Any:
        seen_key["api_key"] = kwargs["api_key"]
        raise probe.ProbeInputError("stop after the credential resolved")

    monkeypatch.setattr(probe, "observe_live", stop)
    code = probe.main(
        _live_args(
            tmp_path,
            "--credential-store-key",
            "STORE_KEY_NAME",
            "--credential-identity-file",
            str(tmp_path / ".omnibase" / ".env"),
        )
    )
    captured = capsys.readouterr()
    assert code == probe.EXIT_INPUT
    assert seen["folder"] == "/shared/env"
    assert seen["requests"] == {"OMN27508_TEST_UNSET": "STORE_KEY_NAME"}
    assert seen["identity"]["INFISICAL_ADDR"] == "http://store.invalid"
    assert seen_key["api_key"] == _SECRET_VALUE
    assert _SECRET_VALUE not in captured.out + captured.err
    assert _SECRET_VALUE not in (tmp_path / "record.json").read_text(encoding="utf-8")


@pytest.mark.unit
def test_an_unreadable_store_key_exits_2_naming_env_var_key_and_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from omnibase_infra.handlers import c16_credential_store as store

    monkeypatch.delenv("OMN27508_TEST_UNSET", raising=False)
    (tmp_path / ".omnibase").mkdir()
    (tmp_path / ".omnibase" / ".env").write_text(_STORE_IDENTITY, encoding="utf-8")

    def refuse(*_: Any, **__: Any) -> dict[str, str]:
        raise store.HostStoreError("/shared/env does not answer for: STORE_KEY_NAME")

    monkeypatch.setattr(store, "read_host_store", refuse)
    code = probe.main(
        _live_args(
            tmp_path,
            "--credential-store-key",
            "STORE_KEY_NAME",
            "--credential-identity-file",
            str(tmp_path / ".omnibase" / ".env"),
        )
    )
    err = capsys.readouterr().err
    assert code == probe.EXIT_INPUT == 2
    for named in ("OMN27508_TEST_UNSET", "STORE_KEY_NAME", "/shared/env"):
        assert named in err


@pytest.mark.unit
def test_an_unset_credential_with_no_store_key_names_the_by_reference_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OMN27508_TEST_UNSET", raising=False)
    code = probe.main(_live_args(tmp_path))
    assert code == probe.EXIT_INPUT == 2
    assert "--credential-store-key" in capsys.readouterr().err
