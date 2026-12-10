# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26922 -- a 404 window from the deploy agent is retried, and a real mismatch still fails.

Measured on omnibase_infra run 47391845683 (merge 8dc8cb919ab1, receipt at
2026-12-04T18:24:01Z): ``deployed_revision`` read INDETERMINATE because the
deploy agent answered HTTP 404 for the run's correlation id for 27 minutes, and
no receipt followed once the agent came back.

These regressions drive the real convergence loop over an injected clock, lane
and agent:

* a 404 window followed by a healthy agent whose build lands is OK, found
  within one poll interval of the lane converging (the retry);
* a lane that never reaches the newest build, once the agent has accepted, is
  still FAIL (a mismatched revision never reads PASS);
* a 404 window that outlasts the job's own clock is INDETERMINATE, which the
  receipt layer treats as binding-only, so a later converged run may answer for
  it, whereas the same check as FAIL is never answered for.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from scripts.ci.check_dev_lane_staleness import (
    Ancestry,
    EnumConvergenceOutcome,
    LaneRevision,
    ModelAcceptanceProbe,
    ModelAgentAcceptance,
    convergence_check_outcome,
    run_convergence_wait,
)
from scripts.ci.lab_pass_receipt import (
    EnumLabLane,
    EnumLabPassResult,
    ModelLabPassCheck,
    ModelLabPassReceipt,
    is_binding_only_failure,
    parse_check_argument,
)

pytestmark = pytest.mark.unit

MERGE_SHA = "8dc8cb919ab1e5f6a7b8c9d0e1f2a3b4c5d6e7f8"
STALE_SHA = "c9576e6fd14d0a1b2c3d4e5f60718293a4b5c6d7"
CORRELATION_ID = "0a3d0f1e-1111-4c2a-9f3b-2a6c8d4e5f60"
T0 = datetime(2026, 12, 4, 17, 57, 0, tzinfo=UTC)
POLL = timedelta(seconds=60)
DECLARED = timedelta(minutes=25)
NO_JOB = (
    f"the deploy agent reports no job for correlation {CORRELATION_ID} "
    "(HTTP 404). The command has not been handed to the agent yet, so the "
    "lane's budget has not started."
)


class _Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def _lane(revision: str) -> LaneRevision:
    return LaneRevision(
        revision=revision,
        compose_project="omnibase-infra",
        build_source="workspace",
        state="running",
    )


def _wait(
    *,
    agent_answers_from: timedelta,
    converges_after: timedelta | None,
    wall_clock: timedelta,
):
    """The real loop; the agent 404s until ``agent_answers_from`` after T0."""
    clock = _Clock()

    def read_lane() -> LaneRevision:
        if converges_after is not None and clock.now >= T0 + converges_after:
            return _lane(MERGE_SHA)
        return _lane(STALE_SHA)

    def ancestry(observed: str) -> Ancestry | None:
        relation = "identical" if observed == MERGE_SHA else "ancestor"
        return Ancestry(
            relation=relation, commits_ahead=0, observed_on_branch=True, branch="dev"
        )

    def acceptance() -> ModelAcceptanceProbe:
        if clock.now < T0 + agent_answers_from:
            return ModelAcceptanceProbe(acceptance=None, reason=NO_JOB)
        return ModelAcceptanceProbe(
            acceptance=ModelAgentAcceptance(
                correlation_id=CORRELATION_ID,
                accepted_at=T0 + agent_answers_from,
                source=f"http://host.docker.internal:8098/job/{CORRELATION_ID}",
            ),
            reason="",
        )

    result = run_convergence_wait(
        expected_revision=MERGE_SHA,
        read_lane=read_lane,
        resolve_ancestry=ancestry,
        resolve_acceptance=acceptance,
        declared_budget=DECLARED,
        wall_clock=wall_clock,
        poll_interval=POLL,
        clock=clock,
        sleep=clock.sleep,
    )
    return result


def test_a_27_minute_404_window_then_a_healthy_agent_converges_within_one_poll() -> (
    None
):
    """Run 47391845683's window, with the wall clock able to outlast it.

    The agent has no job for 27 minutes (the 404), accepts, and the lane
    converges three minutes after. The loop keeps asking through the window
    and reports OK within one poll interval of the convergence.
    """
    converges_after = timedelta(minutes=30)
    result = _wait(
        agent_answers_from=timedelta(minutes=27),
        converges_after=converges_after,
        wall_clock=timedelta(minutes=40),
    )
    assert result.outcome is EnumConvergenceOutcome.OK
    assert result.waited >= converges_after
    assert result.waited - converges_after <= POLL
    assert result.budget.acceptance is not None


def test_the_ok_verdict_maps_to_a_passing_check() -> None:
    result = _wait(
        agent_answers_from=timedelta(minutes=27),
        converges_after=timedelta(minutes=30),
        wall_clock=timedelta(minutes=40),
    )
    assert convergence_check_outcome(result.outcome).value == "pass"


def test_a_lane_that_never_reaches_the_newest_build_still_fails() -> None:
    """Positive control: the retry never turns a mismatched revision into a pass."""
    result = _wait(
        agent_answers_from=timedelta(minutes=5),
        converges_after=None,
        wall_clock=timedelta(minutes=60),
    )
    assert result.outcome is EnumConvergenceOutcome.FAIL
    assert result.lane.revision == STALE_SHA


def test_a_404_window_longer_than_the_job_clock_is_indeterminate_not_fail() -> None:
    result = _wait(
        agent_answers_from=timedelta(minutes=36),
        converges_after=timedelta(minutes=50),
        wall_clock=timedelta(minutes=28),
    )
    assert result.outcome is EnumConvergenceOutcome.INDETERMINATE
    assert "no job for correlation" in result.reason


def _receipt(check_outcome: str) -> ModelLabPassReceipt:
    check: ModelLabPassCheck = parse_check_argument(
        f"deployed_revision:{check_outcome}:lane at {STALE_SHA[:12]}"
    )
    return ModelLabPassReceipt(
        sha=MERGE_SHA,
        lane=EnumLabLane.COMPOSE_DEV,
        started_at=T0,
        finished_at=T0 + timedelta(minutes=27),
        result=EnumLabPassResult.FAIL,
        checks=(check,),
        agent_command_id=CORRELATION_ID,
    )


def test_an_indeterminate_deployed_revision_is_answerable_by_a_later_run() -> None:
    assert is_binding_only_failure(_receipt("indeterminate")) is True


def test_a_failed_deployed_revision_is_never_answerable_by_a_later_run() -> None:
    assert is_binding_only_failure(_receipt("fail")) is False
