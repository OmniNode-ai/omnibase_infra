# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The FSM reducer's fold reaches the bus through the runtime's own wiring (OMN-21052).

The other reducer tests call ``delta()`` or ``handle()`` directly, so none of them
runs the step after the handler returns. The runtime does: it wires the node from
its contract and applies the dispatch result. A reducer return classified as a
projection needs a projection effect that no runtime configures for this node, so
the apply raised and the folded state (REJECTED, or the breaker's FAILED) reached
no topic.

Every hop here goes through ``wire_from_manifest`` on the contract on disk and an
in-memory bus. Nothing is mocked.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.event_bus.topic_constants import derive_event_type_alias_for_topic
from omnibase_infra.models import ModelNodeIdentity
from omnibase_infra.models.coding_agent import (
    EnumAgentSandbox,
    EnumCodingAgent,
    EnumCodingAgentEventKind,
    EnumCodingAgentFsmState,
    ModelCodingAgentEvent,
    ModelCodingAgentFsmState,
)
from omnibase_infra.models.coding_agent.model_coding_agent_fsm_advance import (
    ModelCodingAgentFsmAdvance,
)
from omnibase_infra.runtime.auto_wiring import (
    discover_contracts_from_paths,
    wire_from_manifest,
)
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

pytestmark = pytest.mark.unit

_CONTRACT = (
    Path(__file__).resolve().parents[4]
    / "src/omnibase_infra/nodes/node_coding_agent_fsm_reducer/contract.yaml"
)
_ADVANCE_TOPIC = "onex.evt.omnibase-infra.coding-agent-fsm-advance.v1"  # onex-topic-allow: the reducer's input topic this wiring test drives
_STATE_TOPIC = "onex.evt.omnibase-infra.coding-agent-fsm-state-updated.v1"  # onex-topic-allow: the topic the folded state must reach


class _ReducerOnTheBus:
    """The reducer node wired as the runtime wires it, plus a state-topic tap."""

    def __init__(self) -> None:
        self.bus = EventBusInmemory()
        self.states: asyncio.Queue[ModelCodingAgentFsmState] = asyncio.Queue()

    async def start(self) -> None:
        await self.bus.start()
        engine = MessageDispatchEngine()
        report = await wire_from_manifest(
            manifest=discover_contracts_from_paths([_CONTRACT]),
            dispatch_engine=engine,
            event_bus=self.bus,
            environment="test",
        )
        assert report.total_failed == 0, report.results
        engine.freeze()
        await self.bus.subscribe(
            _STATE_TOPIC,
            ModelNodeIdentity(
                env="test", service="test", node_name="state-tap", version="1.0.0"
            ),
            self._tap,
        )

    async def _tap(self, message: ModelEventMessage) -> None:
        body = json.loads(message.value)
        self.states.put_nowait(ModelCodingAgentFsmState.model_validate(body["payload"]))

    async def fold(
        self, state: ModelCodingAgentFsmState, event: ModelCodingAgentEvent
    ) -> ModelCodingAgentFsmState:
        await self.bus.publish_envelope(
            ModelEventEnvelope(
                payload=ModelCodingAgentFsmAdvance(state=state, event=event),
                correlation_id=state.correlation_id,
                event_type=derive_event_type_alias_for_topic(_ADVANCE_TOPIC),
            ),
            topic=_ADVANCE_TOPIC,
        )
        return await asyncio.wait_for(self.states.get(), timeout=5)


def _state(
    correlation_id: UUID,
    current: EnumCodingAgentFsmState,
    *,
    max_consecutive_failures: int = 3,
) -> ModelCodingAgentFsmState:
    return ModelCodingAgentFsmState(
        correlation_id=correlation_id,
        agent=EnumCodingAgent.CLAUDE,
        sandbox=EnumAgentSandbox.READ_ONLY,
        current_state=current,
        invoke_attempts=1 if current == EnumCodingAgentFsmState.INVOKING else 0,
        max_consecutive_failures=max_consecutive_failures,
        # Above the breaker threshold, so only the breaker can end the run.
        max_read_only_retries=10,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("declared_failures", [2, 3])
async def test_breaker_trips_to_failed_after_the_declared_failures(
    declared_failures: int,
) -> None:
    correlation_id = uuid4()
    reducer = _ReducerOnTheBus()
    await reducer.start()
    state = _state(
        correlation_id,
        EnumCodingAgentFsmState.INVOKING,
        max_consecutive_failures=declared_failures,
    )
    failed = ModelCodingAgentEvent(
        correlation_id=correlation_id, kind=EnumCodingAgentEventKind.INVOKE_FAILED
    )

    try:
        for attempt in range(1, declared_failures):
            state = await reducer.fold(state, failed)
            assert state.current_state == EnumCodingAgentFsmState.INVOKING
            assert state.consecutive_failures == attempt
        state = await reducer.fold(state, failed)
    finally:
        await reducer.bus.close()

    assert state.current_state == EnumCodingAgentFsmState.FAILED
    assert state.consecutive_failures == declared_failures
    assert (state.error_message or "").startswith("circuit breaker:")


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
