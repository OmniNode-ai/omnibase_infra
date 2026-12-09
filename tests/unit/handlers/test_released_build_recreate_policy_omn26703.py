# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""An overdue or cap-released dev build goes through the recreate policy (OMN-26703).

The deploy agent decided ``deferred:probe_window`` for omnimarket ``a58276b7`` on 2026-12-03
(earliest start moved from 02:56Z to 04:34Z). Once the probe-deferral cap releases a converge,
it asks the dev recreate window as ``agent/idle-converge``; off the hour the window holds it
``window_missed`` and the merge waits for the next :00. A released requester builds now, and
the policy holds it the declared released gap after the last recreate.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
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
OFF_HOUR = datetime(2026, 12, 3, 2, 34, tzinfo=UTC)
RELEASED = "agent/idle-converge-released"
OVERDUE = "agent/overdue-dev-merge-build"


def _declared() -> ModelDevRecreatePolicy:
    env: dict[str, str] = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.startswith("#"):
            env[key] = value
    return ModelDevRecreatePolicy.from_env(env)


def _ask(
    requester: str, last: datetime | None = None, now: datetime = OFF_HOUR
) -> object:
    return HandlerDevRecreateWindow().handle(
        ModelDevRecreateRequest(
            policy=_declared(), now=now, requested_by=requester, last_recreate_at=last
        )
    )


@pytest.mark.parametrize("requester", [RELEASED, OVERDUE])
def test_a_released_request_builds_off_the_hour(requester: str) -> None:
    decision = _ask(requester)
    assert decision.verdict is EnumDevRecreateVerdict.RECREATE
    assert decision.reason is EnumDevRecreateReason.RELEASED


@pytest.mark.parametrize("requester", [RELEASED, OVERDUE])
def test_a_released_request_is_held_the_declared_gap_after_the_last_recreate(
    requester: str,
) -> None:
    last = OFF_HOUR - timedelta(minutes=20)
    decision = _ask(requester, last)
    assert decision.verdict is EnumDevRecreateVerdict.HOLD
    assert decision.reason is EnumDevRecreateReason.WINDOW_SPENT
    assert decision.next_recreate_at == last + timedelta(
        seconds=_declared().released_gap_seconds()
    )


def test_a_released_request_builds_once_the_gap_has_passed() -> None:
    last = OFF_HOUR - timedelta(seconds=_declared().released_gap_seconds())
    assert _ask(RELEASED, last).verdict is EnumDevRecreateVerdict.RECREATE


def test_the_ordinary_converge_is_still_held_off_the_hour() -> None:
    decision = _ask("agent/idle-converge")
    assert decision.verdict is EnumDevRecreateVerdict.HOLD
    assert decision.reason is EnumDevRecreateReason.WINDOW_MISSED
