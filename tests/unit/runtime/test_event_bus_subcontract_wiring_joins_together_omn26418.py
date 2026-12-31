# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A subcontract's topics join together, and a failed join loses no handle (OMN-26418).

Counted, never timed: the fake bus records how many ``subscribe`` calls are
inside the join at once. A serial loop peaks at one; topics joining together
peak at the number of topics.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock

import pytest

from omnibase_core.models.contracts.subcontracts.model_event_bus_subcontract import (
    ModelEventBusSubcontract,
)
from omnibase_core.models.primitives.model_semver import ModelSemVer
from omnibase_infra.runtime.event_bus_subcontract_wiring import (
    EventBusSubcontractWiring,
)

if TYPE_CHECKING:
    from omnibase_core.protocols.event_bus.protocol_event_bus_subscriber import (
        ProtocolEventBusSubscriber,
    )

pytestmark = [pytest.mark.unit]

# The delegation orchestrator subscribes nine topics; so does this subcontract.
_TOPICS = [f"onex.evt.test.joins-together-{n}.v1" for n in range(9)]


class _GatedBus:
    """A bus whose subscribe returns only once every topic is inside it."""

    def __init__(
        self,
        expected: int,
        failing: frozenset[str] = frozenset(),
        *,
        fail_first: bool = False,
    ) -> None:
        self._expected = expected
        self._failing = failing
        self._inside = 0
        self.peak_inside = 0
        self.stopped: list[str] = []
        self._all_inside = asyncio.Event()
        self._refusal_done = asyncio.Event() if fail_first else None

    async def subscribe(
        self, topic: str, node_identity: object = None, on_message: object = None
    ) -> object:
        self._inside += 1
        self.peak_inside = max(self.peak_inside, self._inside)
        if self._inside >= self._expected:
            self._all_inside.set()
        # A serial caller never gets past this wait; the guard turns that hang
        # into a counted failure instead of a stuck test.
        await asyncio.wait_for(self._all_inside.wait(), timeout=2)
        self._inside -= 1
        refusal_done = self._refusal_done
        if topic in self._failing:
            if refusal_done is not None:
                # Release the other joins only after this one has raised.
                task = asyncio.current_task()
                assert task is not None
                task.add_done_callback(lambda _: refusal_done.set())
            raise RuntimeError(f"broker refused {topic}")
        if refusal_done is not None:
            await asyncio.wait_for(refusal_done.wait(), timeout=2)

        async def _unsubscribe() -> None:
            self.stopped.append(topic)

        return _unsubscribe


def _wiring(bus: _GatedBus) -> EventBusSubcontractWiring:
    return EventBusSubcontractWiring(
        event_bus=cast("ProtocolEventBusSubscriber", bus),
        dispatch_engine=AsyncMock(),
        environment="dev",
        node_name="test-node",
        service="test-service",
        version="v1",
    )


def _subcontract() -> ModelEventBusSubcontract:
    return ModelEventBusSubcontract(
        version=ModelSemVer(major=1, minor=0, patch=0),
        subscribe_topics=list(_TOPICS),
    )


@pytest.mark.asyncio
async def test_every_subcontract_topic_is_inside_the_join_at_once() -> None:
    bus = _GatedBus(expected=len(_TOPICS))
    wiring = _wiring(bus)

    await wiring.wire_subscriptions(_subcontract(), node_name="test-node")

    assert bus.peak_inside == len(_TOPICS)
    await wiring.cleanup()
    assert sorted(bus.stopped) == sorted(_TOPICS)


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_first", [False, True], ids=["together", "failure-first"])
async def test_a_failed_join_raises_and_keeps_every_joined_handle(
    fail_first: bool,
) -> None:
    """The plugin cleans up as soon as the first refusal reaches it."""
    bus = _GatedBus(
        expected=len(_TOPICS), failing=frozenset({_TOPICS[4]}), fail_first=fail_first
    )
    wiring = _wiring(bus)

    with pytest.raises(RuntimeError, match="broker refused"):
        await wiring.wire_subscriptions(_subcontract(), node_name="test-node")

    await wiring.cleanup()
    assert sorted(bus.stopped) == sorted(t for t in _TOPICS if t != _TOPICS[4])
