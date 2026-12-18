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

This repository already refuses an unproven replacement of a cancelled matrix row
(OMN-19379, tests/ci/test_ci_summary_gate.py::TestDraftReadySupersessionOmn19379),
so only the own-run half of the omnimarket fix applies here: the gate's own run is
not a replacement, and the rows fail at once with the re-run remedy instead of
waiting the whole deadline.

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


def test_the_recorded_case_fails_at_once_with_the_rerun_remedy_not_at_the_deadline() -> (
    None
):
    """Before the fix both template rows were ``provisional`` on every poll."""
    rows, runs, now, own = _case()
    failures, _in_flight, _swept, _excluded, provisional = _sweep(rows, runs, now, own)
    assert provisional == []
    assert len(failures) == 2
    assert any(f.startswith(TESTS_TEMPLATE) for f in failures)
    assert any(f.startswith(TUI_TEMPLATE) for f in failures)
    assert all(gate.CANCELLED_WITHOUT_REPLACEMENT in f for f in failures)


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


def test_a_named_cancelled_job_fails_with_only_the_own_run_newer() -> None:
    rows, runs, now, own = _case()
    rows.append(_named_cancelled(_old_run(runs, own)))
    failures, _i, _s, _e, _p = _sweep(rows, runs, now, own)
    assert any(
        f.startswith("Unregistered Gate") and gate.CANCELLED_WITHOUT_REPLACEMENT in f
        for f in failures
    )


def test_the_own_run_is_what_held_it_before() -> None:
    rows, runs, now, own = _case()
    rows.append(_named_cancelled(_old_run(runs, own)))
    _f, _i, _s, _e, provisional = _sweep(rows, runs, now, own, own_runs=False)
    assert "Unregistered Gate" in provisional


class TestWiredIntoEvaluateOmn27895:
    """``evaluate`` hands the current run id to every replacement check."""

    @staticmethod
    def _report(*, with_run_id: bool) -> str:
        rows, runs, now, own = _case()
        _code, report = gate.evaluate(
            [],
            check_runs=rows,
            workflow_runs=runs,
            now=now,
            current_run_id=own if with_run_id else None,
        )
        return report

    def test_with_the_run_id_the_rows_fail_with_the_rerun_remedy(self) -> None:
        report = self._report(with_run_id=True)
        assert "cancelled_without_replacement" in report
        assert "awaiting an automatic replacement" not in report

    def test_without_the_run_id_the_own_run_still_holds_them(self) -> None:
        report = self._report(with_run_id=False)
        assert "cancelled_without_replacement" not in report
