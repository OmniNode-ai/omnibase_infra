# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev recreate gate gives back the stamp of an admission whose job never recreated (OMN-24562).

Measured 2026-12-14: each refused ``agent/idle-converge-released`` ask stamped the window at
admission and so renewed the 1800 s released gap (accepted 19:30:14.9Z held the next build
to 20:00:14Z, accepted 19:59:13.9Z to 20:29:13Z) though the job ran no runtime phase.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from omnibase_infra.handlers.dev_recreate_window.handler_dev_recreate_window import (
    DevRecreateWindowGate,
)
from omnibase_infra.models.model_dev_recreate_policy import ModelDevRecreatePolicy
from omnibase_infra.nodes.node_dev_roll_events_effect import (
    runtime_dev_roll_events as roll,
)

pytestmark = pytest.mark.unit

ENV_FILE = Path(__file__).parents[3] / "docker" / "runtime-policy.env"
NOW = datetime(2026, 12, 14, 19, 30, 14, tzinfo=UTC)
PRIOR = NOW - timedelta(hours=3)
REQUESTER = "agent/idle-converge-released"


def _gate(clock: list[datetime]) -> DevRecreateWindowGate:
    env: dict[str, str] = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.startswith("#"):
            env[key] = value
    return DevRecreateWindowGate(
        ModelDevRecreatePolicy.from_env(env),
        lambda _a: True,
        clock=lambda: clock[0],
        last_recreate_at=PRIOR,
    )


def test_the_gate_gives_back_the_stamp_of_an_unspent_admission() -> None:
    clock = [NOW]
    gate = _gate(clock)
    assert gate.permit(REQUESTER, NOW)
    assert gate.last_recreate_at == NOW
    assert gate.unspend()
    assert gate.last_recreate_at == PRIOR
    clock[0] = NOW + timedelta(seconds=10)
    assert gate.permit(REQUESTER, clock[0])


def test_a_spent_window_stays_spent_without_an_unspend() -> None:
    gate = _gate([NOW])
    assert gate.permit(REQUESTER, NOW)
    assert not gate.permit(REQUESTER, NOW + timedelta(seconds=10))
    assert gate.last_recreate_at == NOW


def test_unspend_with_no_admission_changes_nothing() -> None:
    gate = _gate([NOW])
    assert not gate.unspend()
    assert gate.last_recreate_at == PRIOR


class _Store:
    def __init__(self, state_dir: Path, active: bool = False) -> None:
        self.state_dir = state_dir
        self._active = active

    def has_active_job(self) -> bool:
        return self._active


def _record(state_dir: Path, accepted: datetime, *, runtime: str | None) -> None:
    phases = {} if runtime is None else {"runtime": runtime}
    (state_dir / f"{accepted.timestamp()}.json").write_text(
        json.dumps(
            {
                "status": "failed",
                "accepted_at": accepted.isoformat(),
                "command": {"runtime_lane": "dev"},
                "phase_results": phases,
            }
        ),
        encoding="utf-8",
    )


def test_a_job_the_guard_refused_ran_no_runtime_so_its_stamp_is_given_back(
    tmp_path: Path,
) -> None:
    """Accepted 19:30:14Z, refused before the runtime phase: the next ask is not held 30 minutes."""
    gate = _gate([NOW])
    assert gate.permit(REQUESTER, NOW)
    _record(tmp_path, NOW + timedelta(seconds=1), runtime=None)
    observed = roll.newest_dev_recreate(tmp_path)
    assert observed is None
    assert roll.unspend_unran_window(gate, _Store(tmp_path), observed)
    assert gate.last_recreate_at == PRIOR
    assert gate.allow(REQUESTER, observed, "")


def test_a_job_that_ran_the_runtime_phase_keeps_the_window_spent(
    tmp_path: Path,
) -> None:
    gate = _gate([NOW])
    assert gate.permit(REQUESTER, NOW)
    _record(tmp_path, NOW + timedelta(seconds=1), runtime="failed")
    observed = roll.newest_dev_recreate(tmp_path)
    assert observed is not None
    assert not roll.unspend_unran_window(gate, _Store(tmp_path), observed)
    assert gate.last_recreate_at == NOW


def test_a_job_still_active_or_not_yet_accepted_keeps_the_stamp(tmp_path: Path) -> None:
    gate = _gate([NOW])
    assert gate.permit(REQUESTER, NOW)
    assert not roll.unspend_unran_window(gate, _Store(tmp_path), None)
    _record(tmp_path, NOW + timedelta(seconds=1), runtime=None)
    assert not roll.unspend_unran_window(gate, _Store(tmp_path, active=True), None)
    assert gate.last_recreate_at == NOW
