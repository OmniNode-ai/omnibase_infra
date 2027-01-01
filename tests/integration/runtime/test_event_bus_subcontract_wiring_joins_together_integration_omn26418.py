# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A subcontract's topics join together over the real in-memory bus (OMN-26418).

Counted, never timed: the gated bus records how many ``subscribe`` calls are
inside the join at once. A serial loop peaks at one; topics joining together
peak at the number of topics. Nothing about the bus is mocked.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.models.event_bus.model_loaded_event_bus_subcontract import (
    ModelLoadedEventBusSubcontract,
)
from omnibase_infra.runtime.event_bus_subcontract_wiring import (
    EventBusSubcontractWiring,
    load_event_bus_subcontract,
)

if TYPE_CHECKING:
    from omnibase_core.protocols.event_bus.protocol_event_bus_subscriber import (
        ProtocolEventBusSubscriber,
    )

pytestmark = [pytest.mark.integration]

_CONTRACT_PATH = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "omnibase_infra"
    / "nodes"
    / "node_registration_orchestrator"
    / "contract.yaml"
)


class _GatedInmemoryBus(EventBusInmemory):
    """Real in-memory bus whose subscribe returns only once all topics are inside."""

    def __init__(self, expected: int, failing: frozenset[str] = frozenset()) -> None:
        super().__init__(environment="dev", group="default")
        self._expected = expected
        self._failing = failing
        self._inside = 0
        self.peak_inside = 0
        self._all_inside = asyncio.Event()

    async def subscribe(self, *args: Any, **kwargs: Any) -> Any:
        topic = kwargs.get("topic", args[0] if args else "")
        self._inside += 1
        self.peak_inside = max(self.peak_inside, self._inside)
        if self._inside >= self._expected:
            self._all_inside.set()
        await asyncio.wait_for(self._all_inside.wait(), timeout=2)
        self._inside -= 1
        if topic in self._failing:
            raise RuntimeError(f"broker refused {topic}")
        return await super().subscribe(*args, **kwargs)


def _wiring(bus: EventBusInmemory) -> EventBusSubcontractWiring:
    return EventBusSubcontractWiring(
        event_bus=cast("ProtocolEventBusSubscriber", bus),
        dispatch_engine=AsyncMock(),
        environment="dev",
        node_name="node_registration_orchestrator",
        service="node_registration_orchestrator",
        version="v1",
    )


def _load_subcontract() -> tuple[ModelLoadedEventBusSubcontract, list[str]]:
    subcontract = load_event_bus_subcontract(_CONTRACT_PATH)
    assert subcontract is not None
    topics = list(subcontract.subscribe_topics)
    assert len(topics) > 1
    return subcontract, topics


@pytest.mark.asyncio
async def test_every_subcontract_topic_is_inside_the_join_at_once() -> None:
    subcontract, topics = _load_subcontract()
    bus = _GatedInmemoryBus(expected=len(topics))
    wiring = _wiring(bus)
    try:
        await bus.start()
        await wiring.wire_subscriptions(
            subcontract, node_name="node_registration_orchestrator"
        )
        assert bus.peak_inside == len(topics)
        for topic in topics:
            resolved = wiring.resolve_topic(topic)
            count = await bus.get_subscriber_count(resolved)
            assert count == 1
        await wiring.cleanup()
        total = await bus.get_subscriber_count()
        assert total == 0
    finally:
        await bus.close()


@pytest.mark.asyncio
async def test_a_refused_topic_raises_and_keeps_every_other_subscription() -> None:
    subcontract, topics = _load_subcontract()
    refused = _wiring(_GatedInmemoryBus(expected=len(topics))).resolve_topic(topics[0])
    bus = _GatedInmemoryBus(expected=len(topics), failing=frozenset({refused}))
    wiring = _wiring(bus)
    try:
        await bus.start()
        with pytest.raises(RuntimeError, match="broker refused"):
            await wiring.wire_subscriptions(
                subcontract, node_name="node_registration_orchestrator"
            )
        for topic in topics[1:]:
            resolved = wiring.resolve_topic(topic)
            count = await bus.get_subscriber_count(resolved)
            assert count == 1
        refused_count = await bus.get_subscriber_count(refused)
        assert refused_count == 0
        await wiring.cleanup()
        total = await bus.get_subscriber_count()
        assert total == 0
    finally:
        await bus.close()
