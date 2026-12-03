# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A merge during the chain canary run builds right after the run ends (OMN-19998).

Reads the committed probe schedule (``config/lab_probe_windows.yaml``) and the declared
runtime policy (``docker/runtime-policy.env``) from disk, replays a merge at 21:43Z through
the real window gate minute by minute, and checks the first admitted build.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from deploy_agent.idle_converge import load_probe_windows, probe_blocking

from omnibase_infra.handlers.dev_recreate_window.handler_dev_recreate_window import (
    DevRecreateWindowGate,
)
from omnibase_infra.models.model_dev_recreate_policy import ModelDevRecreatePolicy
from omnibase_infra.nodes.node_dev_roll_events_effect.runtime_dev_roll_events import (
    window_admits,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_ENV = REPO_ROOT / "docker" / "runtime-policy.env"
REQUESTER = "agent/overdue-dev-merge-build"
MERGE = datetime(2026, 11, 30, 21, 43, tzinfo=UTC)
PROBE_ENDS = datetime(2026, 11, 30, 22, 46, tzinfo=UTC)


def _declared_policy() -> ModelDevRecreatePolicy:
    env: dict[str, str] = {}
    for line in POLICY_ENV.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.startswith("#"):
            env[key] = value
    return ModelDevRecreatePolicy.from_env(env)


def _first_build(*, with_release: bool) -> datetime | None:
    windows = load_probe_windows(REPO_ROOT)
    clock = [MERGE]
    gate = DevRecreateWindowGate(
        _declared_policy(), lambda announcement: True, clock=lambda: clock[0]
    )
    agent = SimpleNamespace(_recreate_gate=gate, job_store=None)
    if not with_release:
        agent._recreate_window_release = None
    now = MERGE
    while now <= MERGE + timedelta(hours=3):
        clock[0] = now
        if probe_blocking(now, windows) is None and window_admits(agent, REQUESTER):
            return now
        now += timedelta(minutes=1)
    return None


@pytest.mark.integration
def test_merge_during_the_probe_builds_right_after_the_probe_ends() -> None:
    first = _first_build(with_release=True)
    assert first is not None
    assert PROBE_ENDS < first <= PROBE_ENDS + timedelta(minutes=5)


@pytest.mark.integration
def test_without_the_release_the_same_merge_waits_for_the_next_odd_hour() -> None:
    assert _first_build(with_release=False) == datetime(2026, 11, 30, 23, 0, tzinfo=UTC)
