# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26922 -- a receipt's ``lane_sync`` reads that receipt lane's census, not the daemon's.

Measured on omnibase_infra run 47391845683 (merge 8dc8cb919ab1, receipt at
2026-12-04T18:24:01Z): the receipt failed ``lane_sync`` on four findings, every
one about a neighbour lane that its own build was recreating. The receipt's own
lane had no finding. The census ran with no ``--lane``, so a neighbour's
refresh failed a lane that had nothing wrong.

The regressions replay a census that honours ``--lane`` and assert (a) the
emitter's wiring asks the census for the receipt lane only, (b) a neighbour's
findings no longer fail the receipt, (c) a finding on the receipt's own lane
still fails it, (d) a receipt lane with no declared census lane keeps the
daemon-wide read.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from scripts.ci import lab_pass_receipt as receipt

pytestmark = pytest.mark.unit

REAL_CHECK_LANE_SYNC = receipt.check_lane_sync

OWN_LANE = receipt.EnumLabLane.COMPOSE_DEV.value
OWN_CENSUS_LANE = receipt.CENSUS_LANES[OWN_LANE]
NEIGHBOUR_CENSUS_LANE = "neighbour"
UNDECLARED_LANE = receipt.EnumLabLane.COMPOSE_DEV_202.value


def _finding(lane: str, container: str) -> dict[str, str]:
    return {
        "container": container,
        "detail": "required service container is not running (desired replicas=1)",
        "kind": "container_absent",
        "lane": lane,
        "severity": "critical",
    }


class _LaneAwareCensus:
    """A census that honours ``--lane`` the way ``lane-census-check.sh`` does."""

    def __init__(self, findings: Sequence[Mapping[str, Any]]) -> None:
        self._findings = list(findings)
        self.argvs: list[list[str]] = []

    def __call__(
        self,
        argv: Sequence[str],
        *,
        timeout: float,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        argv = list(argv)
        if argv[:3] == ["docker", "info", "--format"]:
            return subprocess.CompletedProcess(argv, 0, "host-a\n", "")
        self.argvs.append(argv)
        lanes = [OWN_CENSUS_LANE, NEIGHBOUR_CENSUS_LANE]
        if "--lane" in argv:
            lanes = [argv[argv.index("--lane") + 1]]
        findings = [f for f in self._findings if f["lane"] in lanes]
        plan = {
            "host": "host-a",
            "lanes_checked": lanes,
            "findings": findings,
            "has_drift": bool(findings),
        }
        return subprocess.CompletedProcess(
            argv, 8 if findings else 0, json.dumps(plan), ""
        )


def _probe_lane_sync(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    census: _LaneAwareCensus,
    receipt_lane: str,
) -> dict[str, Any]:
    """Run ``probe-lane`` as the emitter does, with the census replaced by ``census``."""
    from types import SimpleNamespace

    def passing(name: str, *args: Any, **kwargs: Any) -> Any:
        return receipt.ModelLabPassCheck(name=name, ok=True, evidence="healthy")

    monkeypatch.setattr(
        receipt,
        "check_lane_sync",
        lambda **kwargs: REAL_CHECK_LANE_SYNC(runner=census, **kwargs),
    )
    monkeypatch.setattr(
        receipt,
        "wait_for_lane_ready",
        lambda *args: SimpleNamespace(
            phrase="ready", granted_seconds=0, waited_seconds=0
        ),
    )
    monkeypatch.setattr(receipt, "check_ready", passing)
    monkeypatch.setattr(
        receipt,
        "check_health_dimensions_observed",
        lambda *args: passing("health_dimensions"),
    )
    monkeypatch.setattr(
        receipt, "check_projections_ready", lambda *args: passing("projection_ready")
    )
    argv = [
        "probe-lane",
        "--lane",
        receipt_lane,
        "--main-url",
        "http://main",
        "--effects-url",
        "http://effects",
        "--projection-url",
        "http://projection",
        "--settle-timeout-seconds",
        "0",
    ]
    assert receipt.main(argv) == 0
    checks = json.loads(capsys.readouterr().out)
    return next(c for c in checks if c["name"] == "lane_sync")


def test_the_emitter_asks_the_census_for_the_receipt_lane_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    census = _LaneAwareCensus([])
    sync = _probe_lane_sync(monkeypatch, capsys, census, OWN_LANE)
    assert sync["ok"] is True, sync
    argv = census.argvs[-1]
    assert argv[argv.index("--lane") + 1] == OWN_CENSUS_LANE


def test_a_neighbour_lanes_refresh_does_not_fail_the_receipt(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    findings = [_finding(NEIGHBOUR_CENSUS_LANE, "neighbour-effects")]
    sync = _probe_lane_sync(monkeypatch, capsys, _LaneAwareCensus(findings), OWN_LANE)
    assert sync["ok"] is True, sync
    # Positive control: the same census read daemon-wide still fails and names it.
    unscoped = REAL_CHECK_LANE_SYNC(runner=_LaneAwareCensus(findings))
    assert not unscoped.ok
    assert "neighbour-effects" in unscoped.evidence


def test_a_finding_on_the_receipts_own_lane_still_fails_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    findings = [
        _finding(NEIGHBOUR_CENSUS_LANE, "neighbour-effects"),
        _finding(OWN_CENSUS_LANE, "own-runtime"),
    ]
    sync = _probe_lane_sync(monkeypatch, capsys, _LaneAwareCensus(findings), OWN_LANE)
    assert sync["ok"] is False
    assert "own-runtime" in sync["evidence"]
    assert "neighbour-effects" not in sync["evidence"]


def test_a_receipt_lane_with_no_declared_census_lane_keeps_the_daemon_wide_read(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert UNDECLARED_LANE not in receipt.CENSUS_LANES
    census = _LaneAwareCensus([_finding(NEIGHBOUR_CENSUS_LANE, "neighbour-effects")])
    sync = _probe_lane_sync(monkeypatch, capsys, census, UNDECLARED_LANE)
    assert sync["ok"] is False
    assert "--lane" not in census.argvs[-1]
