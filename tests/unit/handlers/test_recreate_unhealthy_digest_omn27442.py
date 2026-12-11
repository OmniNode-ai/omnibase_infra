# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev runtime is never recreated onto an image digest it already recreated unhealthy (OMN-27442).

The omni-201 dev runtime was recreated at 15:32Z, 15:59Z and 16:24Z on 2026-12-11, all on the
same 13:05:53Z build. The window decision only counted time, so the same unhealthy build was
recreated onto every window. The decision now refuses a target digest the caller names among
the digests it already recreated unhealthy, with a typed reason, whoever asks.

Run with ``-k unhealthy_digest``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from omnibase_infra.enums.enum_dev_recreate_reason import EnumDevRecreateReason
from omnibase_infra.enums.enum_dev_recreate_verdict import EnumDevRecreateVerdict
from omnibase_infra.handlers.dev_recreate_window.handler_dev_recreate_window import (
    DevRecreateWindowGate,
    HandlerDevRecreateWindow,
)
from omnibase_infra.models.model_dev_recreate_announcement import (
    ModelDevRecreateAnnouncement,
)
from omnibase_infra.models.model_dev_recreate_policy import ModelDevRecreatePolicy
from omnibase_infra.models.model_dev_recreate_request import ModelDevRecreateRequest

pytestmark = pytest.mark.unit

ENV_FILE = Path(__file__).parents[3] / "docker" / "runtime-policy.env"
BAD = "sha256:" + "a" * 64
GOOD = "sha256:" + "b" * 64
WINDOW_OPEN = datetime(2026, 12, 11, 16, 1, tzinfo=UTC)


def _policy() -> ModelDevRecreatePolicy:
    env: dict[str, str] = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.startswith("#"):
            env[key] = value
    return ModelDevRecreatePolicy.from_env(env)


def _gate(sent: list[ModelDevRecreateAnnouncement]) -> DevRecreateWindowGate:
    return DevRecreateWindowGate(
        _policy(), lambda a: sent.append(a) or True, clock=lambda: WINDOW_OPEN
    )


def test_unhealthy_digest_second_recreate_is_refused_with_a_typed_reason() -> None:
    sent: list[ModelDevRecreateAnnouncement] = []
    gate = _gate(sent)
    # First recreate onto BAD: nothing is known against it yet.
    assert gate.permit("agent/idle-converge", WINDOW_OPEN, target_image_digest=BAD)
    # It came up unhealthy; a window later the same digest is asked again.
    later = WINDOW_OPEN + timedelta(hours=1)
    assert not gate.permit(
        "agent/idle-converge",
        later,
        target_image_digest=BAD,
        unhealthy_image_digests=(BAD,),
    )
    assert gate.last_decision is not None
    assert gate.last_decision.verdict is EnumDevRecreateVerdict.HOLD
    assert gate.last_decision.reason is EnumDevRecreateReason.IMAGE_RECREATED_UNHEALTHY


def test_unhealthy_digest_refuses_a_pinned_fix_requester_too() -> None:
    policy = _policy()
    requester = policy.pinned_fix_requester_prefixes[0]
    decision = HandlerDevRecreateWindow().handle(
        ModelDevRecreateRequest(
            policy=policy,
            now=WINDOW_OPEN,
            requested_by=requester,
            target_image_digest=BAD,
            unhealthy_image_digests=(BAD,),
        )
    )
    assert decision.verdict is EnumDevRecreateVerdict.HOLD
    assert decision.reason is EnumDevRecreateReason.IMAGE_RECREATED_UNHEALTHY


def test_unhealthy_digest_a_different_digest_is_still_admitted() -> None:
    """Positive control: only the named digest is refused."""
    decision = HandlerDevRecreateWindow().handle(
        ModelDevRecreateRequest(
            policy=_policy(),
            now=WINDOW_OPEN,
            requested_by="agent/idle-converge",
            target_image_digest=GOOD,
            unhealthy_image_digests=(BAD,),
        )
    )
    assert decision.verdict is EnumDevRecreateVerdict.RECREATE


def test_unhealthy_digest_unread_target_is_not_refused() -> None:
    decision = HandlerDevRecreateWindow().handle(
        ModelDevRecreateRequest(
            policy=_policy(),
            now=WINDOW_OPEN,
            requested_by="agent/idle-converge",
            unhealthy_image_digests=(BAD,),
        )
    )
    assert decision.verdict is EnumDevRecreateVerdict.RECREATE
