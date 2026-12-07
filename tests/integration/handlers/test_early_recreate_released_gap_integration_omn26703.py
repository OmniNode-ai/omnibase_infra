# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Early-recreate released gap read from the committed policy file (OMN-26703).

The deployed policy env file is parsed into the policy model and drives the real recreate
window handler: a released-class requester is admitted again 1800 seconds after the last
recreate, never earlier.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from omnibase_infra.enums.enum_dev_recreate_verdict import EnumDevRecreateVerdict
from omnibase_infra.handlers.dev_recreate_window.handler_dev_recreate_window import (
    HandlerDevRecreateWindow,
)
from omnibase_infra.models.model_dev_recreate_policy import ModelDevRecreatePolicy
from omnibase_infra.models.model_dev_recreate_request import ModelDevRecreateRequest

ENV_FILE = Path(__file__).parents[3] / "docker" / "runtime-policy.env"
LAST = datetime(2026, 12, 7, 2, 5, tzinfo=UTC)


def _policy() -> ModelDevRecreatePolicy:
    env: dict[str, str] = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.startswith("#"):
            env[key] = value
    return ModelDevRecreatePolicy.from_env(env)


def _verdict(now: datetime) -> EnumDevRecreateVerdict:
    return (
        HandlerDevRecreateWindow()
        .handle(
            ModelDevRecreateRequest(
                policy=_policy(),
                now=now,
                requested_by="agent/overdue-dev-merge-build",
                last_recreate_at=LAST,
            )
        )
        .verdict
    )


def test_released_gap_from_deployed_policy_file_admits_at_half_the_window() -> None:
    gap = timedelta(seconds=_policy().released_min_gap_seconds)
    assert gap == timedelta(seconds=1800)
    assert _verdict(LAST + gap - timedelta(minutes=1)) is EnumDevRecreateVerdict.HOLD
    assert _verdict(LAST + gap) is EnumDevRecreateVerdict.RECREATE
