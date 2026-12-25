# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A rebuild command that names a dev runtime member is refused (OMN-28269).

The member redeploy path was deleted: the lab dev runtime runs on Kubernetes and is
rolled by the lab roll, so no deploy agent rebuilds a member. A command that still
carries ``member`` must be refused by the command contract before the load gate. It
must never be read as an ordinary rebuild of the main runtime.

Run with ``-k member_command_refused``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
from deploy_agent.events import EnumRejectionReason

from tests.unit.test_window_not_spent_by_fenced_command_omn26703 import (
    _consumer,
    _lane_build,
    _OneWindowGate,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("member", ["h202", "delegation:h053"])
def test_member_command_refused_before_the_load_gate(member: str) -> None:
    gate = _OneWindowGate()
    consumer = _consumer(gate)
    consumer._quarantine_record = Mock()
    payload: dict[str, Any] = _lane_build().model_dump(mode="json") | {
        "member": member,
        "_signature": "a" * 64,
    }
    message = SimpleNamespace(
        value=payload, topic="t", partition=0, offset=1, key=None, timestamp=None
    )

    # The host of the command is the agent's own, the case the old fence admitted.
    with (
        patch("deploy_agent.consumer.verify_command", return_value=True),
        patch("platform.node", return_value=member.rpartition(":")[2]),
    ):
        outcome = consumer._process_message(message)

    assert outcome == (None, EnumRejectionReason.INVALID_PAYLOAD.value)
    assert gate.asked == 0, "a refused command never asks the recreate window"
    assert "member" in consumer._quarantine_record.call_args.kwargs["detail"]
