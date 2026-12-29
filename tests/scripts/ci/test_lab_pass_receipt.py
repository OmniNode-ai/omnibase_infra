# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19233: staging delivery requires the compose-dev receipt of the proof subject.

Operator ruling 2026-09-23 (decision S of the unified verification plan): the
staging delivery gate requires the compose-dev lane's lab-pass receipt; missing,
failed or unreadable compose-dev evidence prevents promotion; another lane's
PASS never substitutes. The ruling's bounded wait is the plan's PS-5, not a wait
inside the 10-minute gate job:

1. no compose-dev receipt for the subject refuses PENDING while the subject's
   rebuild is in flight, and ABSENT otherwise;
2. the compose-dev emitter re-runs the refused gate once it uploads a PASS for
   the same subject (tests/scripts/ci/test_lab_pass_rerun_selector.py);
3. a read more than 14,400 s after the delivery run's first gate read refuses
   TIMED_OUT, even when a PASS has since arrived, and is never a pass.

MEASURED, AND WHY THIS EXISTS. Between 2026-09-22T19:27Z and 2026-09-23T06:20Z
all ten successful staging deliveries passed on the kind-cluster onex-lab boot
receipt alone, while the last compose-dev PASS was over ten hours stale: the
own-sha gate step was any-of across lanes (plan section 0b).

Every refusal here has a flipped sibling that passes on the same surface once
the missing fact is supplied.
"""

from __future__ import annotations

import io
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from scripts.ci.lab_pass_receipt import (
    ANY_OF_DEFAULT_LANES,
    DELIVERY_OVERALL_BOUND_SECONDS,
    EnumGateToken,
    EnumLabLane,
    ModelDeliveryRun,
    ReceiptLookupError,
    evaluate_gate,
    main,
    rerun_refused_deliveries,
    resolve_first_gate_read,
    select_refused_deliveries,
    verdict_artifact_name,
)
from tests.scripts.ci._lab_pass_fixtures import (
    GATE_JOB,
    RECEIPT_REPO,
    REPO,
    SHA_3E4A,
    SHA_4ACA,
    SHA_DF6F,
    FakeSurface,
    receipt,
    ts,
)

pytestmark = pytest.mark.unit

REQUIRED = EnumLabLane.K8S_DEV
PERSISTENT_LAB = EnumLabLane.ONEX_LAB_K3S
SHA_6320 = "6320f4b4e2" + "0" * 30


def _gate(
    surface: FakeSurface,
    monkeypatch: pytest.MonkeyPatch,
    *,
    sha: str,
    subject: str | None = None,
    first_read_at: Any = None,
    now: Any = None,
    verdict_path: Path | None = None,
) -> tuple[int, str]:
    monkeypatch.setattr("scripts.ci.lab_pass_receipt._gh_api", surface)
    read_at = now or ts("2026-09-23T12:00:00Z")
    out = io.StringIO()
    code = evaluate_gate(
        REPO,
        sha,
        list(ANY_OF_DEFAULT_LANES),
        out,
        required=[REQUIRED],
        required_sha=subject,
        first_read_at=first_read_at,
        overall_bound_seconds=DELIVERY_OVERALL_BOUND_SECONDS,
        now=lambda: read_at,
        verdict_out=verdict_path,
    )
    return code, out.getvalue()


def _verdict(path: Path) -> dict[str, Any]:
    body = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(body, dict)
    return body


# --------------------------------------------------------------------------- #
# AC1 -- another lane's PASS with no k8s-dev receipt is refused, naming it.    #
# --------------------------------------------------------------------------- #
class TestRequiredLaneSelection:
    def test_missing_lane_onex_lab_pass_alone_is_refused_naming_k8s_dev(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        surface.add(receipt(SHA_4ACA, PERSISTENT_LAB))
        verdict = tmp_path / "verdict.json"
        code, output = _gate(surface, monkeypatch, sha=SHA_4ACA, verdict_path=verdict)
        assert code == 1
        assert "REQUIRED lane k8s-dev does not pass" in output
        assert "token=ABSENT" in output
        body = _verdict(verdict)
        assert body["token"] == "ABSENT"
        assert body["lanes"] == {"k8s-dev": "ABSENT"}
        assert body["subject"] == SHA_4ACA

    def test_missing_lane_positive_control_k8s_dev_pass_passes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        surface.add(receipt(SHA_4ACA, PERSISTENT_LAB), receipt(SHA_4ACA, REQUIRED))
        verdict = tmp_path / "verdict.json"
        code, output = _gate(surface, monkeypatch, sha=SHA_4ACA, verdict_path=verdict)
        assert code == 0, output
        assert _verdict(verdict)["token"] == "PASS"

    # --------------------------------------------------------------------- #
    # AC2 -- a k8s-dev FAIL beside another lane's PASS is refused.       #
    # --------------------------------------------------------------------- #
    def test_k8s_dev_fail_beside_other_pass_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        surface.add(
            receipt(SHA_4ACA, PERSISTENT_LAB),
            receipt(SHA_4ACA, EnumLabLane.ONEX_LAB_K3S),
            receipt(SHA_4ACA, REQUIRED, outcome="fail"),
        )
        verdict = tmp_path / "verdict.json"
        code, output = _gate(surface, monkeypatch, sha=SHA_4ACA, verdict_path=verdict)
        assert code == 1
        assert "token=FAIL" in output
        assert _verdict(verdict)["token"] == "FAIL"

    def test_k8s_dev_fail_beside_other_pass_indeterminate_only_is_its_own_token(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """PS-3 R2: a receipt whose only non-passing checks are INDETERMINATE
        refuses, under a token the re-run selector may act on."""
        surface = FakeSurface()
        surface.add(
            receipt(SHA_4ACA, PERSISTENT_LAB),
            receipt(SHA_4ACA, REQUIRED, outcome="indeterminate"),
        )
        verdict = tmp_path / "verdict.json"
        code, _ = _gate(surface, monkeypatch, sha=SHA_4ACA, verdict_path=verdict)
        assert code == 1
        assert _verdict(verdict)["token"] == "INDETERMINATE"

    def test_k8s_dev_unreadable_surface_is_refused_unreadable(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface(fail_paths=("lab-pass-receipt-k8s-dev-",))
        surface.add(receipt(SHA_4ACA, PERSISTENT_LAB))
        verdict = tmp_path / "verdict.json"
        code, _ = _gate(surface, monkeypatch, sha=SHA_4ACA, verdict_path=verdict)
        assert code == 1
        assert _verdict(verdict)["token"] == "UNREADABLE"

    def test_k8s_dev_unreadable_surface_with_no_other_pass_is_refused_unreadable(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface(fail_paths=("lab-pass-receipt-k8s-dev-",))
        verdict = tmp_path / "verdict.json"
        code, _ = _gate(surface, monkeypatch, sha=SHA_4ACA, verdict_path=verdict)
        assert code == 1
        assert _verdict(verdict)["token"] == "UNREADABLE"

    def test_subject_is_named_when_the_delivered_sha_inherits(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """S.2: a delivered sha that is not runtime-affecting is judged on its
        PS-1 subject's receipt, and the refusal names the subject."""
        surface = FakeSurface()
        surface.add(receipt(SHA_DF6F, PERSISTENT_LAB))
        verdict = tmp_path / "verdict.json"
        code, output = _gate(
            surface,
            monkeypatch,
            sha=SHA_DF6F,
            subject=SHA_3E4A,
            verdict_path=verdict,
        )
        assert code == 1
        assert f"does not pass for sha {SHA_3E4A}" in output
        body = _verdict(verdict)
        assert body["sha"] == SHA_DF6F
        assert body["subject"] == SHA_3E4A


# --------------------------------------------------------------------------- #
# AC6 -- a late-arriving receipt: refused ABSENT, passed on re-run.  #
# --------------------------------------------------------------------------- #
WORKFLOW = "deliver-dev-candidate-to-staging.yml"


class _Delivery:
    """One staging delivery run, driven as production drives it.

    ``read`` is one attempt of the gate step, with the lab dev receipts read in
    the writer's repository; its verdict is uploaded for the writer to read.
    ``writer_reruns`` is the writer's re-run step and returns what it asked
    GitHub to re-run.
    """

    def __init__(
        self,
        surface: FakeSurface,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        *,
        sha: str,
        subject: str,
    ) -> None:
        self.surface = surface
        self.monkeypatch = monkeypatch
        self.tmp_path = tmp_path
        self.sha = sha
        self.subject = subject
        self.run_id = 35812000001
        self.attempt = 0
        self.rerun_path = f"repos/{REPO}/actions/runs/{self.run_id}/rerun-failed-jobs"
        monkeypatch.setattr("scripts.ci.lab_pass_receipt._gh_api", surface)

    def read(self, at: str) -> tuple[int, dict[str, Any]]:
        self.attempt += 1
        self.surface.jobs[(self.run_id, self.attempt)] = [
            {"name": GATE_JOB, "started_at": at, "conclusion": "failure"}
        ]
        first = resolve_first_gate_read(
            REPO, self.run_id, self.attempt, GATE_JOB, now=lambda: ts(at)
        )
        path = self.tmp_path / f"attempt{self.attempt}.json"
        code = evaluate_gate(
            REPO,
            self.sha,
            list(ANY_OF_DEFAULT_LANES),
            io.StringIO(),
            required=[REQUIRED],
            required_sha=self.subject,
            first_read_at=first,
            overall_bound_seconds=DELIVERY_OVERALL_BOUND_SECONDS,
            now=lambda: ts(at),
            verdict_out=path,
            run_id=self.run_id,
            run_attempt=self.attempt,
            receipt_repo=RECEIPT_REPO,
        )
        body = _verdict(path)
        self.surface.extra_artifacts[
            verdict_artifact_name(self.run_id, self.attempt)
        ] = ("verdict.json", json.dumps(body))
        self.surface.runs[WORKFLOW] = [
            {
                "id": self.run_id,
                "created_at": "2026-09-22T19:30:00Z",
                "status": "completed",
                "conclusion": "failure" if code else "success",
                "run_attempt": self.attempt,
            }
        ]
        return code, body

    def writer_reruns(self, at: str) -> list[str]:
        posted: list[str] = []
        self.monkeypatch.setattr(
            "scripts.ci.lab_pass_receipt._gh_api_post", posted.append
        )
        out = io.StringIO()
        code = rerun_refused_deliveries(
            REPO,
            [self.subject],
            workflow=WORKFLOW,
            branch="dev",
            bound_seconds=DELIVERY_OVERALL_BOUND_SECONDS,
            out=out,
            now=lambda: ts(at),
            receipt_repo=RECEIPT_REPO,
        )
        assert code == 0, out.getvalue()
        return posted


class TestLateArrivingReceipt:
    def test_late_arriving_receipt_rerun_4aca83d9_absent_then_pass(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The measured 4aca83d9 ordering: the gate read at 19:44:29Z before the
        receipt existed, the lab dev PASS was written at 19:47:04Z,
        and the re-run read passes."""
        surface = FakeSurface()
        run = _Delivery(surface, monkeypatch, tmp_path, sha=SHA_4ACA, subject=SHA_4ACA)

        code, body = run.read("2026-09-22T19:44:29Z")
        assert code == 1
        assert body["token"] == "ABSENT"
        assert body["first_read_at"] == "2026-09-22T19:44:29Z"

        # No PASS yet: nothing is re-run, and a re-run by hand is still refused.
        assert run.writer_reruns("2026-09-22T19:45:00Z") == []
        code, body = run.read("2026-09-22T19:46:00Z")
        assert (code, body["token"]) == (1, "ABSENT")

        surface.write_dev_lane(running=SHA_4ACA, subject=SHA_4ACA)  # 19:47:04Z
        assert run.writer_reruns("2026-09-22T19:47:10Z") == [run.rerun_path]
        code, body = run.read("2026-09-22T19:50:00Z")
        assert (code, body["token"]) == (0, "PASS")
        assert body["elapsed_seconds"] == 331

    def test_late_arriving_receipt_rerun_3e4aaded_r1_absent_then_pass(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The 3e4aaded R1 case: attempt 1 of the writer wrote no receipt, so
        the gate (delivering df6ffe02, whose PS-1 subject is 3e4aaded) reads
        ABSENT. Attempt 2's PASS arrives at 06:13:23Z for the revision the pod
        runs and for its subject, and the re-run read passes."""
        surface = FakeSurface()
        run = _Delivery(surface, monkeypatch, tmp_path, sha=SHA_DF6F, subject=SHA_3E4A)

        code, body = run.read("2026-09-23T03:40:00Z")
        assert code == 1
        assert body["token"] == "ABSENT"

        assert run.writer_reruns("2026-09-23T05:00:00Z") == []
        code, body = run.read("2026-09-23T05:01:00Z")
        assert (code, body["token"]) == (1, "ABSENT")

        surface.write_dev_lane(running=SHA_DF6F, subject=SHA_3E4A)  # 06:13:23Z
        assert run.writer_reruns("2026-09-23T06:14:00Z") == [run.rerun_path]
        code, body = run.read("2026-09-23T06:15:00Z")
        assert (code, body["token"]) == (0, "PASS")

    def test_late_arriving_receipt_rerun_subject_proven_before_delivered_commit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The pod runs the subject first and the delivered commit later. The
        re-run in between is refused under a token the writer still re-runs."""
        surface = FakeSurface()
        run = _Delivery(surface, monkeypatch, tmp_path, sha=SHA_DF6F, subject=SHA_3E4A)
        assert run.read("2026-09-23T03:40:00Z")[0] == 1

        surface.write_dev_lane(running=SHA_3E4A, subject=SHA_3E4A)
        assert run.writer_reruns("2026-09-23T04:00:00Z") == [run.rerun_path]
        code, body = run.read("2026-09-23T04:01:00Z")
        assert (code, body["token"]) == (1, "ABSENT")

        surface.write_dev_lane(running=SHA_DF6F, subject=SHA_3E4A)
        assert run.writer_reruns("2026-09-23T04:10:00Z") == [run.rerun_path]
        code, body = run.read("2026-09-23T04:11:00Z")
        assert (code, body["token"]) == (0, "PASS")

    def test_late_arriving_receipt_rerun_delivered_commit_alone_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        surface.written.append(receipt(SHA_DF6F, REQUIRED))
        run = _Delivery(surface, monkeypatch, tmp_path, sha=SHA_DF6F, subject=SHA_3E4A)
        code, body = run.read("2026-09-23T03:40:00Z")
        assert (code, body["token"]) == (1, "ABSENT")

    def test_late_arriving_receipt_rerun_indeterminate_delivered_commit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        surface.written.append(receipt(SHA_DF6F, REQUIRED, outcome="indeterminate"))
        surface.written.append(receipt(SHA_3E4A, REQUIRED))
        run = _Delivery(surface, monkeypatch, tmp_path, sha=SHA_DF6F, subject=SHA_3E4A)
        code, body = run.read("2026-09-23T03:40:00Z")
        assert (code, body["token"]) == (1, "INDETERMINATE")
        assert run.writer_reruns("2026-09-23T03:50:00Z") == [run.rerun_path]

    def test_late_arriving_receipt_rerun_delivered_commit_fail_is_not_rerun(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        surface.written.append(receipt(SHA_DF6F, REQUIRED, outcome="fail"))
        surface.written.append(receipt(SHA_3E4A, REQUIRED))
        run = _Delivery(surface, monkeypatch, tmp_path, sha=SHA_DF6F, subject=SHA_3E4A)
        code, body = run.read("2026-09-23T03:40:00Z")
        assert (code, body["token"]) == (1, "ANY_OF_UNMET")
        assert run.writer_reruns("2026-09-23T03:50:00Z") == []

    def test_late_arriving_receipt_rerun_subject_fail_is_not_rerun(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        surface.written.append(receipt(SHA_3E4A, REQUIRED, outcome="fail"))
        run = _Delivery(surface, monkeypatch, tmp_path, sha=SHA_DF6F, subject=SHA_3E4A)
        code, body = run.read("2026-09-23T03:40:00Z")
        assert (code, body["token"]) == (1, "FAIL")
        assert run.writer_reruns("2026-09-23T03:50:00Z") == []

    def test_late_arriving_receipt_rerun_6320f4b4e2_no_receipt_on_any_lane(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        first = tmp_path / "attempt1.json"
        code, _ = _gate(
            surface,
            monkeypatch,
            sha=SHA_6320,
            now=ts("2026-12-27T03:42:23Z"),
            verdict_path=first,
        )
        assert code == 1
        body = _verdict(first)
        assert body["token"] == "ABSENT"
        assert body["lanes"] == {"k8s-dev": "ABSENT"}
        run = ModelDeliveryRun(
            run_id=52049854021,
            created_at=ts("2026-12-27T03:00:00Z"),
            status="completed",
            conclusion="failure",
            run_attempt=1,
            verdict={**body, "run_id": 52049854021, "run_attempt": 1},
        )
        selected, _ = select_refused_deliveries(
            SHA_6320,
            [run],
            now=ts("2026-12-27T06:30:00Z"),
            bound_seconds=DELIVERY_OVERALL_BOUND_SECONDS,
        )
        assert selected == [run]
        surface.add(receipt(SHA_6320, REQUIRED))
        code, output = _gate(
            surface,
            monkeypatch,
            sha=SHA_6320,
            first_read_at=ts("2026-12-27T03:42:23Z"),
            now=ts("2026-12-27T06:30:00Z"),
        )
        assert code == 0, output

    def test_late_arriving_receipt_rerun_indeterminate_only_at_delivered_commit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        surface.add(receipt(SHA_6320, REQUIRED, outcome="indeterminate"))
        first = tmp_path / "attempt1.json"
        code, _ = _gate(
            surface,
            monkeypatch,
            sha=SHA_6320,
            now=ts("2026-12-27T03:42:23Z"),
            verdict_path=first,
        )
        assert code == 1
        body = _verdict(first)
        assert body["token"] == "INDETERMINATE"
        assert body["lanes"] == {"k8s-dev": "INDETERMINATE"}
        run = ModelDeliveryRun(
            run_id=52049854021,
            created_at=ts("2026-12-27T03:00:00Z"),
            status="completed",
            conclusion="failure",
            run_attempt=1,
            verdict={**body, "run_id": 52049854021, "run_attempt": 1},
        )
        selected, _ = select_refused_deliveries(
            SHA_6320,
            [run],
            now=ts("2026-12-27T06:30:00Z"),
            bound_seconds=DELIVERY_OVERALL_BOUND_SECONDS,
        )
        assert selected == [run]
        surface.add(receipt(SHA_6320, REQUIRED))
        code, output = _gate(
            surface,
            monkeypatch,
            sha=SHA_6320,
            first_read_at=ts("2026-12-27T03:42:23Z"),
            now=ts("2026-12-27T06:30:00Z"),
        )
        assert code == 0, output

    def test_late_arriving_receipt_rerun_fail_on_another_any_of_lane_keeps_any_of_unmet(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        surface.add(receipt(SHA_6320, EnumLabLane.ONEX_LAB_K3S, outcome="fail"))
        verdict = tmp_path / "verdict.json"
        code, _ = _gate(surface, monkeypatch, sha=SHA_6320, verdict_path=verdict)
        assert code == 1
        assert _verdict(verdict)["token"] == "ANY_OF_UNMET"

    def test_late_arriving_receipt_rerun_lab_dev_fail_stays_fail(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        surface.add(receipt(SHA_6320, REQUIRED, outcome="fail"))
        verdict = tmp_path / "verdict.json"
        code, _ = _gate(surface, monkeypatch, sha=SHA_6320, verdict_path=verdict)
        assert code == 1
        assert _verdict(verdict)["token"] == "FAIL"

    def test_late_arriving_receipt_rerun_past_bound_stays_timed_out(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        verdict = tmp_path / "verdict.json"
        code, _ = _gate(
            surface,
            monkeypatch,
            sha=SHA_6320,
            first_read_at=ts("2026-12-27T00:00:00Z"),
            now=ts("2026-12-27T06:00:00Z"),
            verdict_path=verdict,
        )
        assert code == 1
        assert _verdict(verdict)["token"] == "TIMED_OUT"


# --------------------------------------------------------------------------- #
# AC7 -- the overall bound: TIMED_OUT past 14,400 s, never a pass.              #
# --------------------------------------------------------------------------- #
class TestOverallBound:
    FIRST = ts("2026-09-23T03:00:00Z")

    def _with_pass(self) -> FakeSurface:
        surface = FakeSurface()
        surface.add(receipt(SHA_4ACA, PERSISTENT_LAB), receipt(SHA_4ACA, REQUIRED))
        return surface

    def test_timed_out_at_overall_bound_refuses_even_with_a_pass(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        verdict = tmp_path / "v.json"
        code, output = _gate(
            self._with_pass(),
            monkeypatch,
            sha=SHA_4ACA,
            first_read_at=self.FIRST,
            now=self.FIRST + timedelta(seconds=14_401),
            verdict_path=verdict,
        )
        assert code == 1
        assert "token=TIMED_OUT" in output
        assert "PASSED" not in output
        # Every lane reads PASS: the refusal must not claim one does not.
        assert "a required lane does not carry a PASS" not in output
        assert _verdict(verdict)["token"] == "TIMED_OUT"

    def test_timed_out_at_overall_bound_a_read_at_14399_with_a_pass_passes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, output = _gate(
            self._with_pass(),
            monkeypatch,
            sha=SHA_4ACA,
            first_read_at=self.FIRST,
            now=self.FIRST + timedelta(seconds=14_399),
        )
        assert code == 0, output

    def test_timed_out_at_overall_bound_is_distinct_from_the_other_tokens(
        self,
    ) -> None:
        tokens = {
            EnumGateToken.TIMED_OUT,
            EnumGateToken.PENDING,
            EnumGateToken.ABSENT,
            EnumGateToken.FAIL,
        }
        assert len({t.value for t in tokens}) == 4
        assert EnumGateToken.TIMED_OUT is not EnumGateToken.PASS

    def test_timed_out_at_overall_bound_the_bound_is_four_hours(self) -> None:
        # 10,963 s (3e4aaded's queue bound) + 2,700 s (one verify run) = 13,663,
        # rounded up to four hours. Changing it is a ruling, not a constant.
        assert DELIVERY_OVERALL_BOUND_SECONDS == 14_400

    def test_timed_out_at_overall_bound_past_bound_absent_is_timed_out(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        surface.add(receipt(SHA_4ACA, PERSISTENT_LAB))
        verdict = tmp_path / "v.json"
        code, _ = _gate(
            surface,
            monkeypatch,
            sha=SHA_4ACA,
            first_read_at=self.FIRST,
            now=self.FIRST + timedelta(seconds=20_000),
            verdict_path=verdict,
        )
        assert code == 1
        assert _verdict(verdict)["token"] == "TIMED_OUT"

    def test_timed_out_at_overall_bound_past_bound_fail_is_timed_out(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface()
        surface.add(receipt(SHA_4ACA, REQUIRED, outcome="fail"))
        verdict = tmp_path / "v.json"
        code, _ = _gate(
            surface,
            monkeypatch,
            sha=SHA_4ACA,
            first_read_at=self.FIRST,
            now=self.FIRST + timedelta(seconds=20_000),
            verdict_path=verdict,
        )
        assert code == 1
        assert _verdict(verdict)["token"] == "TIMED_OUT"


# --------------------------------------------------------------------------- #
# The first gate read of a delivery run, across its attempts.                   #
# --------------------------------------------------------------------------- #
class TestFirstGateRead:
    NOW = ts("2026-09-23T08:00:00Z")

    def test_attempt_one_is_its_own_first_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        surface = FakeSurface()
        monkeypatch.setattr("scripts.ci.lab_pass_receipt._gh_api", surface)
        got = resolve_first_gate_read(REPO, 77, 1, GATE_JOB, now=lambda: self.NOW)
        assert got == self.NOW
        assert surface.reads == []

    def test_a_rerun_reads_the_earliest_prior_gate_job_start(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        surface = FakeSurface(
            jobs={
                (77, 1): [
                    {"name": "Build", "started_at": "2026-09-23T03:00:00Z"},
                    {
                        "name": GATE_JOB,
                        "started_at": "2026-09-23T03:40:00Z",
                        "conclusion": "failure",
                    },
                ],
                (77, 2): [
                    {
                        "name": GATE_JOB,
                        "started_at": "2026-09-23T05:00:00Z",
                        "conclusion": "failure",
                    }
                ],
            }
        )
        monkeypatch.setattr("scripts.ci.lab_pass_receipt._gh_api", surface)
        got = resolve_first_gate_read(REPO, 77, 3, GATE_JOB, now=lambda: self.NOW)
        assert got == ts("2026-09-23T03:40:00Z")

    def test_a_prior_attempt_whose_gate_never_started_does_not_count(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        surface = FakeSurface(
            jobs={
                (77, 1): [
                    {"name": GATE_JOB, "started_at": None, "conclusion": "skipped"}
                ],
            }
        )
        monkeypatch.setattr("scripts.ci.lab_pass_receipt._gh_api", surface)
        got = resolve_first_gate_read(REPO, 77, 2, GATE_JOB, now=lambda: self.NOW)
        assert got == self.NOW

    def test_an_unreadable_jobs_surface_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        surface = FakeSurface(fail_paths=("/attempts/",))
        monkeypatch.setattr("scripts.ci.lab_pass_receipt._gh_api", surface)
        with pytest.raises(ReceiptLookupError):
            resolve_first_gate_read(REPO, 77, 2, GATE_JOB, now=lambda: self.NOW)

    def test_the_cli_refuses_unreadable_when_the_first_read_cannot_be_resolved(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = FakeSurface(fail_paths=("/attempts/",))
        surface.add(receipt(SHA_4ACA, PERSISTENT_LAB), receipt(SHA_4ACA, REQUIRED))
        monkeypatch.setattr("scripts.ci.lab_pass_receipt._gh_api", surface)
        verdict = tmp_path / "v.json"
        code = main(
            [
                "gate",
                "--sha",
                SHA_4ACA,
                "--repo",
                REPO,
                "--require-lane",
                "k8s-dev",
                "--overall-bound-seconds",
                "14400",
                "--run-id",
                "77",
                "--run-attempt",
                "2",
                "--gate-job-name",
                GATE_JOB,
                "--verdict-out",
                str(verdict),
            ]
        )
        assert code == 1
        assert _verdict(verdict)["token"] == "UNREADABLE"
