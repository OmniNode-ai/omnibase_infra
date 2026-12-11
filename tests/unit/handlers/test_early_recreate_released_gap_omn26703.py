# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A merge older than the lag bound recreates dev early, at most twice an hour (OMN-26703).

Recorded rows of 2026-12-07: a runtime merge at 02:13Z reached a dev build queued at
04:00:45Z, 107 minutes later. The released requester (the overdue net, the lag-bound or
probe-cap converge) was held a whole ``window_seconds`` from the last recreate, so one early
recreate an hour was all a merge could count on. The declared released gap is half the window:
operator RULING 2026-11-17T23:39:55Z allows one batched dev restart per 30 minutes.

Run with ``-k early_recreate``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import pytest

from omnibase_infra.enums.enum_dev_recreate_reason import EnumDevRecreateReason
from omnibase_infra.enums.enum_dev_recreate_verdict import EnumDevRecreateVerdict
from omnibase_infra.handlers.dev_recreate_window.handler_dev_recreate_window import (
    HandlerDevRecreateWindow,
)
from omnibase_infra.models.model_dev_recreate_policy import ModelDevRecreatePolicy
from omnibase_infra.models.model_dev_recreate_request import ModelDevRecreateRequest

pytestmark = pytest.mark.unit

ENV_FILE = Path(__file__).parents[3] / "docker" / "runtime-policy.env"
MERGED = datetime(2026, 12, 7, 2, 13, tzinfo=UTC)
QUEUED = datetime(2026, 12, 7, 4, 0, 45, tzinfo=UTC)
LAST_RECREATE = datetime(2026, 12, 7, 2, 5, tzinfo=UTC)
OVERDUE = "agent/overdue-dev-merge-build"


def _declared() -> ModelDevRecreatePolicy:
    env: dict[str, str] = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.startswith("#"):
            env[key] = value
    return ModelDevRecreatePolicy.from_env(env)


def _ask(now: datetime, last: datetime | None) -> object:
    return HandlerDevRecreateWindow().handle(
        ModelDevRecreateRequest(
            policy=_declared(), now=now, requested_by=OVERDUE, last_recreate_at=last
        )
    )


def test_early_recreate_builds_a_merge_older_than_the_bound_inside_the_hour() -> None:
    # 02:35Z: the merge is 22 minutes old; the last recreate (02:05Z) is 30 minutes back.
    decision = _ask(datetime(2026, 12, 7, 2, 35, tzinfo=UTC), LAST_RECREATE)
    assert decision.verdict is EnumDevRecreateVerdict.RECREATE
    assert decision.reason is EnumDevRecreateReason.RELEASED
    assert decision.next_recreate_at < MERGED + timedelta(minutes=45)
    assert QUEUED - decision.next_recreate_at > timedelta(minutes=80)


def test_early_recreate_is_held_inside_the_declared_gap_and_names_when_it_opens() -> (
    None
):
    now = datetime(2026, 12, 7, 2, 34, tzinfo=UTC)
    decision = _ask(now, LAST_RECREATE)
    assert decision.verdict is EnumDevRecreateVerdict.HOLD
    assert decision.reason is EnumDevRecreateReason.WINDOW_SPENT
    gap = _declared().released_min_gap_seconds
    assert gap == 1800
    assert decision.next_recreate_at == LAST_RECREATE + timedelta(seconds=gap)


def test_early_recreate_is_at_most_twice_an_hour() -> None:
    gap = timedelta(seconds=_declared().released_min_gap_seconds)
    start = datetime(2026, 12, 7, 2, 0, tzinfo=UTC)
    admitted: list[datetime] = []
    last: datetime | None = None
    for minute in range(120):
        now = start + timedelta(minutes=minute)
        if _ask(now, last).verdict is EnumDevRecreateVerdict.RECREATE:
            admitted.append(now)
            last = now
    per_hour = [sum(1 for at in admitted if at.hour == h) for h in (2, 3)]
    assert per_hour == [2, 2]
    assert all(b - a >= gap for a, b in pairwise(admitted))


def test_early_recreate_gap_never_exceeds_the_window() -> None:
    policy = _declared()
    assert 0 < policy.released_min_gap_seconds <= policy.window_seconds
    assert policy.window_seconds == 3600


def test_early_recreate_leaves_the_ordinary_converge_on_the_hour() -> None:
    decision = HandlerDevRecreateWindow().handle(
        ModelDevRecreateRequest(
            policy=_declared(),
            now=datetime(2026, 12, 7, 2, 35, tzinfo=UTC),
            requested_by="agent/idle-converge",
            last_recreate_at=None,
        )
    )
    assert decision.verdict is EnumDevRecreateVerdict.HOLD
    assert decision.reason is EnumDevRecreateReason.WINDOW_MISSED
