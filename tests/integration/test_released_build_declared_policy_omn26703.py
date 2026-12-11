# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The declared runtime policy file releases an overdue build off the hour (OMN-26703).

Reads ``docker/runtime-policy.env`` from disk, builds the real policy from it and asks the
window as the deploy agent's released requesters: both build off the hour, and the ordinary
converge is still held for the next window.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from omnibase_infra.enums.enum_dev_recreate_reason import EnumDevRecreateReason
from omnibase_infra.enums.enum_dev_recreate_verdict import EnumDevRecreateVerdict
from omnibase_infra.handlers.dev_recreate_window.handler_dev_recreate_window import (
    HandlerDevRecreateWindow,
)
from omnibase_infra.models.model_dev_recreate_policy import ModelDevRecreatePolicy
from omnibase_infra.models.model_dev_recreate_request import ModelDevRecreateRequest

POLICY_ENV = Path(__file__).resolve().parents[2] / "docker" / "runtime-policy.env"
OFF_HOUR = datetime(2026, 12, 3, 2, 34, tzinfo=UTC)


def _declared_policy() -> ModelDevRecreatePolicy:
    env: dict[str, str] = {}
    for line in POLICY_ENV.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.startswith("#"):
            env[key] = value
    return ModelDevRecreatePolicy.from_env(env)


def _ask(requester: str) -> object:
    return HandlerDevRecreateWindow().handle(
        ModelDevRecreateRequest(
            policy=_declared_policy(), now=OFF_HOUR, requested_by=requester
        )
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "requester", ["agent/idle-converge-released", "agent/overdue-dev-merge-build"]
)
def test_declared_policy_builds_a_released_requester_off_the_hour(
    requester: str,
) -> None:
    decision = _ask(requester)
    assert decision.verdict is EnumDevRecreateVerdict.RECREATE
    assert decision.reason is EnumDevRecreateReason.RELEASED


@pytest.mark.integration
def test_declared_policy_still_holds_the_ordinary_converge_off_the_hour() -> None:
    decision = _ask("agent/idle-converge")
    assert decision.verdict is EnumDevRecreateVerdict.HOLD
    assert decision.reason is EnumDevRecreateReason.WINDOW_MISSED
