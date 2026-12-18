# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""CI Summary never counts its own run as the replacement in flight (OMN-27895).

Recorded case: omnimarket#8199 (a release change), which carries the same gate
logic as this repository. CI Summary job 155200975307 started 14:22Z, polled to
its 90-minute deadline and failed at 15:53Z although the summary it printed said
SUCCESS. A CI run at 13:09Z on the same head had been cancelled before its matrix
expanded and left two cancelled rows with unfilled names::

    Tests (Split ${{ matrix.split }}/${{ needs.detect-changes.outputs.split_count }})
    TUI Pilot (OMN-27617) (Split ${{ matrix.group }}/${{ strategy.job-total }})

``replacement_run_in_flight`` counted any newer, unfinished run of the same
workflow as the replacement. CI Summary's own run is that newer run, so both
rows stayed PENDING for the whole deadline.

The fixture keeps the recorded names, times, event, job id and verdict shape. The
run ids, workflow id and the other job ids are stand-ins: the original payloads
were not retained.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path

import pytest

from scripts.ci import ci_summary_gate as gate

pytestmark = pytest.mark.unit

FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures/omn27895_own_run/mkt8199_cancelled_placeholders.json"
)
TESTS_TEMPLATE = (
    "Tests (Split ${{ matrix.split }}/${{ needs.detect-changes.outputs.split_count }})"
)
TUI_TEMPLATE = (
    "TUI Pilot (OMN-27617) (Split ${{ matrix.group }}/${{ strategy.job-total }})"
)


def _case() -> tuple[list[dict[str, object]], list[dict[str, object]], datetime, int]:
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    now = datetime.fromisoformat(doc["at"].replace("Z", "+00:00"))
    return (
        copy.deepcopy(doc["check_runs"]),
        copy.deepcopy(doc["workflow_runs"]),
        now,
        int(doc["own_run_id"]),
    )


def _named_cancelled(old_run: int) -> dict[str, object]:
    return {
        "id": 155100000099,
        "name": "Unregistered Gate",
        "status": "completed",
        "conclusion": "cancelled",
        "started_at": "2026-12-18T13:09:41Z",
        "completed_at": "2026-12-18T13:09:41Z",
        "html_url": f"https://github.com/OmniNode-ai/omnimarket/actions/runs/{old_run}/job/1",
    }


def _sweep(
    rows: list[dict[str, object]],
    runs: list[dict[str, object]] | None,
    now: datetime,
    own: int,
    *,
    own_runs: bool = True,
) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    return gate.evaluate_external_sweep(
        rows,
        expected=(),
        in_run_names=frozenset(),
        self_name=gate.SELF_JOB_NAME,
        exclusions={},
        events=gate.check_run_event_index(runs),
        now=now,
        own_run_ids=frozenset({own}) if own_runs else frozenset(),
        workflow_runs=runs,
    )


def _old_run(runs: list[dict[str, object]], own: int) -> int:
    return int(str(next(r["id"] for r in runs if r["id"] != own)))


def test_the_recorded_case_replays_with_no_failure_and_no_deadline_wait() -> None:
    """Before the fix both template rows read ``provisional`` on every poll."""
    rows, runs, now, own = _case()
    failures, _in_flight, _swept, excluded, provisional = _sweep(rows, runs, now, own)
    assert failures == []
    assert provisional == []
    assert any(TESTS_TEMPLATE in e for e in excluded)
    assert any(TUI_TEMPLATE in e for e in excluded)


def test_the_gates_own_run_is_never_the_replacement_in_flight() -> None:
    rows, runs, _now, own = _case()
    template = next(r for r in rows if r["name"] == TESTS_TEMPLATE)
    assert gate.replacement_run_in_flight(template, runs)
    assert not gate.replacement_run_in_flight(
        template, runs, own_run_ids=frozenset({own})
    )


def test_another_newer_run_still_holds_when_the_own_run_is_excluded() -> None:
    rows, runs, _now, own = _case()
    template = next(r for r in rows if r["name"] == TESTS_TEMPLATE)
    other = {**next(r for r in runs if r["id"] == own), "id": own + 5}
    assert gate.replacement_run_in_flight(
        template, [*runs, other], own_run_ids=frozenset({own})
    )


class TestUnexpandedMatrixTemplateRowOmn27895:
    def test_replaced_once_the_expanded_jobs_passed(self) -> None:
        rows, runs, _now, _own = _case()
        by_name = gate.latest_check_run_rows(rows)
        for template in (TESTS_TEMPLATE, TUI_TEMPLATE):
            assert (
                gate.unexpanded_template_replacement(by_name[template], by_name, runs)
                == "replaced"
            )

    def test_still_held_while_an_expanded_job_runs(self) -> None:
        rows, runs, now, own = _case()
        running = next(r for r in rows if r["name"] == "Tests (Split 2/4)")
        running.update(status="in_progress", conclusion=None, completed_at=None)
        failures, _i, _s, _e, provisional = _sweep(rows, runs, now, own)
        assert failures == []
        assert provisional == [TESTS_TEMPLATE]

    def test_fails_when_an_expanded_job_failed(self) -> None:
        rows, runs, now, own = _case()
        next(r for r in rows if r["name"] == "Tests (Split 3/4)")["conclusion"] = (
            "failure"
        )
        failures, _i, _s, _e, _p = _sweep(rows, runs, now, own)
        assert len(failures) == 1
        assert failures[0].startswith(TESTS_TEMPLATE)
        assert gate.CANCELLED_WITHOUT_REPLACEMENT in failures[0]

    def test_fails_when_no_expanded_job_exists(self) -> None:
        rows, runs, now, own = _case()
        rows = [
            r
            for r in rows
            if not str(r["name"]).startswith("Tests (Split ")
            or r["name"] == TESTS_TEMPLATE
        ]
        failures, _i, _s, _e, _p = _sweep(rows, runs, now, own)
        assert len(failures) == 1
        assert gate.CANCELLED_WITHOUT_REPLACEMENT in failures[0]

    def test_fails_when_the_expanded_jobs_belong_to_another_workflow(self) -> None:
        rows, runs, now, own = _case()
        for run in runs:
            if run["id"] == own:
                run.update(workflow_id=7, status="completed")
        failures, _i, _s, _e, _p = _sweep(rows, runs, now, own)
        assert len(failures) == 2

    def test_fails_closed_without_the_run_index(self) -> None:
        rows, _runs, now, own = _case()
        failures, _i, _s, _e, _p = _sweep(rows, None, now, own)
        assert len(failures) == 2

    def test_a_template_row_that_is_not_cancelled_is_not_replaced(self) -> None:
        rows, runs, now, own = _case()
        next(r for r in rows if r["name"] == TESTS_TEMPLATE)["conclusion"] = "failure"
        failures, _i, _s, _e, _p = _sweep(rows, runs, now, own)
        assert failures == [f"{TESTS_TEMPLATE} (failure)"]


class TestARealCancelledJobWithNoReplacementStillFailsOmn27895:
    def test_a_named_cancelled_job_fails_with_only_the_own_run_newer(self) -> None:
        rows, runs, now, own = _case()
        rows.append(_named_cancelled(_old_run(runs, own)))
        failures, _i, _s, _e, _p = _sweep(rows, runs, now, own)
        assert any(
            f.startswith("Unregistered Gate")
            and gate.CANCELLED_WITHOUT_REPLACEMENT in f
            for f in failures
        )

    def test_the_own_run_is_what_held_it_before(self) -> None:
        rows, runs, now, own = _case()
        rows.append(_named_cancelled(_old_run(runs, own)))
        _f, _i, _s, _e, provisional = _sweep(rows, runs, now, own, own_runs=False)
        assert "Unregistered Gate" in provisional


class TestWiredIntoEvaluateOmn27895:
    """``evaluate`` hands the current run id to every replacement check."""

    @staticmethod
    def _report(*, with_run_id: bool, real_cancelled: bool) -> str:
        rows, runs, now, own = _case()
        if real_cancelled:
            rows.append(_named_cancelled(_old_run(runs, own)))
        _code, report = gate.evaluate(
            [],
            check_runs=rows,
            workflow_runs=runs,
            now=now,
            current_run_id=own if with_run_id else None,
        )
        return report

    def test_the_recorded_case_names_neither_template_row_as_awaiting(self) -> None:
        report = self._report(with_run_id=True, real_cancelled=False)
        assert "replaced by expanded jobs" in report
        assert "awaiting an automatic replacement" not in report
        assert "cancelled_without_replacement" not in report

    def test_a_real_cancelled_job_fails_with_the_run_id(self) -> None:
        report = self._report(with_run_id=True, real_cancelled=True)
        assert "Unregistered Gate (cancelled_without_replacement" in report

    def test_without_the_run_id_the_own_run_still_holds_it(self) -> None:
        report = self._report(with_run_id=False, real_cancelled=True)
        assert "cancelled_without_replacement" not in report
