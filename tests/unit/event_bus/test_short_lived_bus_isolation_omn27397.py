# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Closing one EventBusKafka never cancels another's consume loops (OMN-27397).

Hypothesis from the 2026-12-13 dev runtime incident: short-lived bus instances
that open and close about once a second share state with the runtime's
long-lived consumers, so a close cancels the long-lived loops. The bus keeps
every task registry on the instance; this holds it to that.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig

if TYPE_CHECKING:
    from aiokafka import AIOKafkaConsumer

pytestmark = pytest.mark.unit

KEY = ("test-topic", "test-group")


def _bus() -> EventBusKafka:
    return EventBusKafka(
        config=ModelKafkaEventBusConfig(bootstrap_servers="localhost:19092")
    )


async def _start(bus: EventBusKafka) -> None:
    with patch(
        "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer"
    ) as producer_cls:
        producer_cls.return_value = MagicMock(start=AsyncMock(), stop=AsyncMock())
        await bus.start()


async def _park() -> None:
    await asyncio.Event().wait()


def _register_loop(bus: EventBusKafka) -> asyncio.Task[None]:
    task = asyncio.create_task(_park())
    bus._group_consumer_tasks[KEY] = task
    bus._group_consumers[KEY] = cast("AIOKafkaConsumer", MagicMock(stop=AsyncMock()))
    return task


async def test_closing_a_short_lived_bus_leaves_the_long_lived_loops_running() -> None:
    long_lived = _bus()
    await _start(long_lived)
    loop = _register_loop(long_lived)
    try:
        for _ in range(3):
            short_lived = _bus()
            await _start(short_lived)
            await short_lived.close()
        await asyncio.sleep(0)
        assert not loop.done()
        assert KEY in long_lived._group_consumer_tasks
    finally:
        await long_lived.close()


async def test_closing_the_bus_that_owns_the_loop_cancels_it() -> None:
    bus = _bus()
    await _start(bus)
    loop = _register_loop(bus)
    await bus.close()
    assert loop.done()
