# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The rejected coding-agent run's REJECTED state reaches the bus (OMN-21052).

The reducer is wired from its contract by ``wire_from_manifest`` on an in-memory
bus, and the folded state is read off the state-updated topic.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from omnibase_infra.models.coding_agent import (
    EnumCodingAgentEventKind,
    EnumCodingAgentFsmState,
    ModelCodingAgentEvent,
)
from tests.unit.nodes.node_coding_agent.test_fsm_breaker_runtime_wiring import (
    _ReducerOnTheBus,
    _state,
)

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_rejected_workspace_advance_publishes_the_rejected_state() -> None:
    correlation_id = uuid4()
    reducer = _ReducerOnTheBus()
    await reducer.start()

    try:
        state = await reducer.fold(
            _state(correlation_id, EnumCodingAgentFsmState.VALIDATING),
            ModelCodingAgentEvent(
                correlation_id=correlation_id,
                kind=EnumCodingAgentEventKind.WORKSPACE_REJECTED,
                error_message="outside the allowed roots",
            ),
        )
    finally:
        await reducer.bus.close()

    assert state.current_state == EnumCodingAgentFsmState.REJECTED
