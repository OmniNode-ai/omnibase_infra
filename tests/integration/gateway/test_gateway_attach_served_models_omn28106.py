# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28106: the gateway session event carries the models an attaching machine serves.

Integration view: the real gateway attach contract is wired by the runtime's own
``wire_from_manifest`` with the real handlers on an in-memory bus, and the records
that reach the session topic for the attach and the heartbeat after it are read.
"""

from __future__ import annotations

import pytest

from tests.unit.nodes.node_gateway_attach_effect.test_attach_carries_served_models import (
    MODELS,
    _attach_then_heartbeat,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def test_wired_gateway_session_events_carry_the_served_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, attached, beat = await _attach_then_heartbeat(
        monkeypatch, {"edge_instance_id": "machine-a", "served_models": MODELS}
    )

    for payload, event_type in ((attached, "ATTACHED"), (beat, "HEARTBEAT_OK")):
        event = payload["session_event"]
        assert isinstance(event, dict)
        assert event["event_type"] == event_type
        assert event["served_models"] == MODELS
