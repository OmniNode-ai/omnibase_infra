# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A dev member command for another host never spends the recreate window (OMN-27442).

On 2026-12-14 the 01:00Z window was taken by job 18f17f70, a member redeploy for host
``alpha`` that the dev-201 agent can only refuse (``foreign_member``). The window is
spent by the first command the gate admits, so the next command read ``window_spent``
and the whole queue waited another hour. The fence sits before the load gate.

Run with ``-k foreign_member``.
"""

from __future__ import annotations

from unittest.mock import patch
from uuid import uuid4

import pytest
from deploy_agent.events import EnumRejectionReason, ModelRebuildRequested

from tests.unit.test_window_not_spent_by_fenced_command_omn26703 import (
    _consumer,
    _OneWindowGate,
    _process,
)

pytestmark = pytest.mark.unit


def _member_command(member: str) -> ModelRebuildRequested:
    return ModelRebuildRequested.model_validate(
        {
            "correlation_id": str(uuid4()),
            "requested_by": "agent/overdue-merge",
            "scope": "runtime",
            "runtime_lane": "dev",
            "build_source": "workspace",
            "git_ref": "a" * 40,
            "rollback": {"actor": "agent/overdue-merge", "reason": "member redeploy"},
            "member": member,
        }
    )


@pytest.mark.parametrize("member", ["alpha", "delegation:alpha"])
def test_foreign_member_is_refused_without_asking_the_window(member: str) -> None:
    gate = _OneWindowGate()
    consumer = _consumer(gate)
    foreign = _member_command(member)
    ordinary = _member_command("")

    with patch("platform.node", return_value="gamma"):
        assert _process(consumer, foreign, 1) == (
            None,
            EnumRejectionReason.FOREIGN_MEMBER.value,
        )
        assert gate.asked == 0, "a foreign member command never asks the window"
        assert _process(consumer, ordinary, 2) == (ordinary, None)
    assert gate.asked == 1, "the command behind it still gets the window"
    consumer.consumer.pause.assert_not_called()


def test_own_member_is_not_refused() -> None:
    gate = _OneWindowGate()
    consumer = _consumer(gate)
    own = _member_command("alpha")

    with patch("platform.node", return_value="ALPHA.lab"):
        assert _process(consumer, own, 1) == (own, None)


def test_an_ordinary_command_is_not_refused() -> None:
    assert _consumer(_OneWindowGate())._refusal(_member_command("")) is None


def test_refusal_names_the_typed_reason_for_a_delegation_member() -> None:
    consumer = _consumer(_OneWindowGate())
    with patch("platform.node", return_value="gamma"):
        assert (
            consumer._refusal(_member_command("delegation:alpha"))
            is EnumRejectionReason.FOREIGN_MEMBER
        )
