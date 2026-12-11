# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26922 -- run 47391845683's receipt, rebuilt with the scoped ``lane_sync`` read.

The run (merge 8dc8cb919ab1, receipt at 2026-12-04T18:24:01Z) failed two checks:
``deployed_revision`` INDETERMINATE (the deploy agent answered HTTP 404 for the
run's correlation id for 27 minutes) and ``lane_sync`` on four findings, all
about a neighbour lane. Each test builds the receipt from the check
``lab_pass_receipt.CENSUS_LANES`` makes the emitter read, so each fails where
that mapping is absent (the merge base) and holds where it is wired.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta

import pytest

from scripts.ci import lab_pass_receipt as receipt

pytestmark = pytest.mark.unit

MERGE_SHA = "8dc8cb919ab1e5f6a7b8c9d0e1f2a3b4c5d6e7f8"
STALE_SHA = "c9576e6fd14d0a1b2c3d4e5f60718293a4b5c6d7"
CORRELATION_ID = "0a3d0f1e-1111-4c2a-9f3b-2a6c8d4e5f60"
T0 = datetime(2026, 12, 4, 17, 57, 0, tzinfo=UTC)
OWN_CENSUS_LANE = receipt.CENSUS_LANES[receipt.EnumLabLane.COMPOSE_DEV.value]
#: The four findings of run 47391845683: every one names the neighbour lane.
NEIGHBOUR_CONTAINERS = ("n-effects", "n-profile-a", "n-profile-b", "n-profile-c")


def _census(
    argv: Sequence[str], *, timeout: float, env: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    argv = list(argv)
    if argv[:3] == ["docker", "info", "--format"]:
        return subprocess.CompletedProcess(argv, 0, "host-a\n", "")
    lanes = [OWN_CENSUS_LANE, "neighbour"]
    if "--lane" in argv:
        lanes = [argv[argv.index("--lane") + 1]]
    findings = (
        [
            {
                "container": c,
                "detail": "container drift",
                "kind": "container_absent",
                "lane": "neighbour",
                "severity": "critical",
            }
            for c in NEIGHBOUR_CONTAINERS
        ]
        if "neighbour" in lanes
        else []
    )
    plan = {
        "host": "host-a",
        "lanes_checked": lanes,
        "findings": findings,
        "has_drift": bool(findings),
    }
    return subprocess.CompletedProcess(argv, 8 if findings else 0, json.dumps(plan), "")


def _emitter_lane_sync() -> receipt.ModelLabPassCheck:
    return receipt.check_lane_sync(lane=OWN_CENSUS_LANE, runner=_census)


def _receipt(deployed_revision: str) -> receipt.ModelLabPassReceipt:
    checks = (
        receipt.parse_check_argument(
            f"deployed_revision:{deployed_revision}:lane at {STALE_SHA[:12]}"
        ),
        _emitter_lane_sync(),
    )
    return receipt.ModelLabPassReceipt(
        sha=MERGE_SHA,
        lane=receipt.EnumLabLane.COMPOSE_DEV,
        started_at=T0,
        finished_at=T0 + timedelta(minutes=27),
        result=receipt.EnumLabPassResult.FAIL,
        checks=checks,
        agent_command_id=CORRELATION_ID,
    )


def test_the_four_neighbour_findings_are_the_whole_lane_sync_failure() -> None:
    """The cause named: the daemon-wide census names all four, the scoped one none."""
    unscoped = receipt.check_lane_sync(runner=_census)
    assert not unscoped.ok
    assert all(c in unscoped.evidence for c in NEIGHBOUR_CONTAINERS)
    assert _emitter_lane_sync().ok


def test_a_404_window_alone_is_answerable_by_a_later_run_once_lane_sync_is_scoped() -> (
    None
):
    """The deploy-window INDETERMINATE no longer rides with a neighbour's lane_sync FAIL."""
    scoped = _receipt("indeterminate")
    assert receipt.is_binding_only_failure(scoped) is True
    unscoped = receipt.ModelLabPassReceipt(
        sha=MERGE_SHA,
        lane=receipt.EnumLabLane.COMPOSE_DEV,
        started_at=T0,
        finished_at=T0 + timedelta(minutes=27),
        result=receipt.EnumLabPassResult.FAIL,
        checks=(scoped.checks[0], receipt.check_lane_sync(runner=_census)),
        agent_command_id=CORRELATION_ID,
    )
    assert receipt.is_binding_only_failure(unscoped) is False


def test_a_mismatched_revision_still_fails_with_lane_sync_scoped() -> None:
    """Positive control: a lane that never reached the newest build is never answerable."""
    failed = _receipt("fail")
    assert failed.checks[1].ok
    assert not failed.checks[0].ok
    assert receipt.is_binding_only_failure(failed) is False
