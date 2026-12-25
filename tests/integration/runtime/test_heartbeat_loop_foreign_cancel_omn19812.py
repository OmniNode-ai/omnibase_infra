# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The heartbeat loop outlives a CancelledError that is not its own (OMN-19812).

A publish can raise ``asyncio.CancelledError`` out of something it awaited while
the heartbeat task itself was never cancelled (the class OMN-17427 handles in
the consume loop). The loop took that as its own cancellation and ended for the
life of the process. The node that carries the consumer-flow window is the only
one whose heartbeat publishes it, so every consumer-flow row of the process
stopped with it and the C28 check read one frozen window.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.runtime.observability import (
    get_consumer_flow_counters,
    reset_consumer_flow_counters,
)
from omnibase_infra.topics import SUFFIX_NODE_HEARTBEAT
from tests.unit.mixins.test_mixin_node_introspection_heartbeat_health import (
    make_service,
    start_loop,
)

pytestmark = pytest.mark.integration


class CancelledPublishBus(EventBusInmemory):
    """In-memory bus whose heartbeat publish can raise a foreign cancellation."""

    def __init__(self) -> None:
        super().__init__()
        self.cancel_next = 0
        self.block = False
        self.blocked = asyncio.Event()

    async def publish_envelope(self, *args: Any, **kwargs: Any) -> Any:
        topic = kwargs.get("topic") if "topic" in kwargs else args[1]
        if topic == SUFFIX_NODE_HEARTBEAT:
            if self.cancel_next > 0:
                self.cancel_next -= 1
                # The awaited future was cancelled; this task was not.
                future: asyncio.Future[None] = (
                    asyncio.get_running_loop().create_future()
                )
                future.cancel()
                await future
            if self.block:
                self.blocked.set()
                await asyncio.Event().wait()
        return await super().publish_envelope(*args, **kwargs)


async def beats(bus: EventBusInmemory) -> list[dict[str, Any]]:
    """Every heartbeat payload on the bus."""
    history = await bus.get_event_history(topic=SUFFIX_NODE_HEARTBEAT)
    return [json.loads(m.value)["payload"] for m in history]


async def wait_for_beats(bus: EventBusInmemory, more_than: int) -> None:
    async with asyncio.timeout(5):
        while len(await beats(bus)) <= more_than:
            await asyncio.sleep(0.005)


async def wait_until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.005)


@pytest.fixture
async def bus() -> AsyncIterator[CancelledPublishBus]:
    reset_consumer_flow_counters()
    flow_bus = CancelledPublishBus()
    await flow_bus.start()
    yield flow_bus
    await flow_bus.close()
    reset_consumer_flow_counters()


@pytest.mark.asyncio
async def test_foreign_cancel_does_not_end_the_loop(bus: CancelledPublishBus) -> None:
    get_consumer_flow_counters().register("group-a", "topic-a")
    service = make_service(bus)
    await start_loop(service)
    try:
        await wait_for_beats(bus, 1)
        bus.cancel_next = 1
        await wait_until(lambda: bus.cancel_next == 0)
        seen = len(await beats(bus))

        await wait_for_beats(bus, seen + 1)

        task = service._heartbeat_task
        assert task is not None and not task.done()
        last = (await beats(bus))[-1]
        assert last["flow_window"] is not None, "flow windows stopped with the beat"
        assert service.heartbeat_health().healthy is True
    finally:
        await service.stop_heartbeat_task()


@pytest.mark.asyncio
async def test_repeated_foreign_cancels_are_counted_as_failed_beats(
    bus: CancelledPublishBus,
) -> None:
    service = make_service(bus)
    bus.cancel_next = 10_000
    await start_loop(service)
    try:
        await wait_until(lambda: service.heartbeat_account.consecutive_failures >= 3)
        assert "CancelledError" in service.heartbeat_account.last_error
    finally:
        bus.cancel_next = 0
        await service.stop_heartbeat_task()


@pytest.mark.asyncio
async def test_cancelling_the_task_during_a_beat_still_stops_it(
    bus: CancelledPublishBus,
) -> None:
    service = make_service(bus)
    bus.block = True
    await start_loop(service)
    task = service._heartbeat_task
    assert task is not None
    await asyncio.wait_for(bus.blocked.wait(), timeout=5)

    await asyncio.wait_for(service.stop_heartbeat_task(), timeout=5)

    assert task.done()
