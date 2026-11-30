# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A window a guarded probe held opens when the probe ends, not an hour later (OMN-19998).

The chain canary (C15) starts at :41 of every odd hour and is declared to take 65 minutes,
so a guarded run covers the start of every even-hour dev recreate window (its exclusion runs
to :46 of the even hour). The window's start grace is five minutes, so a merge that landed
between about :41 and :46 of an odd hour was refused by the probe until :46, found the window
missed, and built at the next odd-hour start, up to 80 minutes after the merge. A window whose
start a guarded probe covered now opens when that probe ends, with the same grace from there.

Run with ``-k probe_release``.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from deploy_agent.idle_converge import load_probe_windows, probe_blocking

from omnibase_infra.handlers.dev_recreate_window.handler_dev_recreate_window import (
    DevRecreateWindowGate,
    probe_release,
)
from omnibase_infra.models.model_dev_recreate_policy import ModelDevRecreatePolicy
from omnibase_infra.nodes.node_dev_roll_events_effect.runtime_dev_roll_events import (
    window_admits,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
POLICY_ENV = REPO_ROOT / "docker" / "runtime-policy.env"
REQUESTER = "agent/overdue-dev-merge-build"
# C15 starts 21:41Z; a merge lands 21:43Z, in the probe's first minutes.
MERGE = datetime(2026, 11, 30, 21, 43, tzinfo=UTC)
PROBE_ENDS = datetime(2026, 11, 30, 22, 46, tzinfo=UTC)


def _policy() -> ModelDevRecreatePolicy:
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
        _policy(), lambda announcement: True, clock=lambda: clock[0]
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


def test_probe_release_builds_right_after_the_probe_ends() -> None:
    first = _first_build(with_release=True)
    assert first is not None
    assert PROBE_ENDS < first <= PROBE_ENDS + timedelta(minutes=5)


def test_probe_release_is_what_removes_the_wait_for_the_next_odd_hour() -> None:
    first = _first_build(with_release=False)
    assert first == datetime(2026, 11, 30, 23, 0, tzinfo=UTC)


def _blocked(windows: list[object]) -> Callable[[datetime], bool]:
    return lambda t: probe_blocking(t, windows) is not None


def test_probe_release_of_an_odd_hour_window_no_probe_covers_is_none() -> None:
    blocked = _blocked(load_probe_windows(REPO_ROOT))
    assert (
        probe_release(datetime(2026, 11, 30, 23, 0, tzinfo=UTC), blocked, 3600) is None
    )


def test_probe_release_of_an_even_hour_window_is_the_minute_after_the_covering_run() -> (
    None
):
    blocked = _blocked(load_probe_windows(REPO_ROOT))
    assert probe_release(
        datetime(2026, 11, 30, 22, 0, tzinfo=UTC), blocked, 3600
    ) == PROBE_ENDS + timedelta(minutes=1)


def test_probe_release_of_a_window_blocked_throughout_stays_closed() -> None:
    always = datetime(2026, 11, 30, 22, 0, tzinfo=UTC)
    assert probe_release(always, lambda t: True, 3600) is None
