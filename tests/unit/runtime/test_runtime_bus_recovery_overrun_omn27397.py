# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A recovery attempt that outlives its time limit ends the process (OMN-27397).

A deadline that only cancels is not enough: a call that swallows the
cancellation keeps the attempt running, so the retry loop never advances and
the runtime stays alive and not ready.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock

import pytest

from omnibase_infra.errors import InfraConnectionError
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.handlers.event_bus_recovering import EventBusRecovering
from omnibase_infra.models.model_event_bus_recovery_config import (
    ModelEventBusRecoveryConfig,
)

pytestmark = pytest.mark.unit

LIMIT_SECONDS = 0.05


def make_bus(exit_codes: asyncio.Queue[int]) -> EventBusRecovering:
    local_bus = EventBusInmemory(max_history=10)
    return EventBusRecovering(
        config=ModelKafkaEventBusConfig(bootstrap_servers="localhost:9092"),
        recovery=ModelEventBusRecoveryConfig(
            initial_backoff_seconds=0.01,
            max_backoff_seconds=0.01,
            backoff_multiplier=1,
            attempt_timeout_seconds=LIMIT_SECONDS,
            empty_assignment_window_seconds=30,
            empty_assignment_check_seconds=5,
            empty_assignment_max_resubscribes=2,
        ),
        local_bus=local_bus,
        local_start=local_bus.start,
        local_close=local_bus.close,
        local_health_check=local_bus.health_check,
        alarm_topic="runtime-bus",
        consumer_group="test-runtime",
        exit_process=exit_codes.put_nowait,
    )


async def swallow_cancellation_until(release: asyncio.Event) -> None:
    while not release.is_set():
        try:
            await release.wait()
        except asyncio.CancelledError:
            continue


def kafka_start(
    then: Callable[[int], Awaitable[None]],
) -> Callable[[EventBusKafka], Awaitable[None]]:
    """Fail the boot connect, then run ``then`` for each recovery connect."""
    calls = 0

    async def start(self: EventBusKafka) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InfraConnectionError("broker unavailable")
        await then(calls)
        self._started = True
        self._shutdown = False

    return start


async def test_connect_that_swallows_cancellation_ends_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exit_codes: asyncio.Queue[int] = asyncio.Queue()
    release = asyncio.Event()

    async def hang(call: int) -> None:
        await swallow_cancellation_until(release)

    monkeypatch.setattr(EventBusKafka, "start", kafka_start(hang))
    bus = make_bus(exit_codes)
    try:
        await bus.start()
        assert await asyncio.wait_for(exit_codes.get(), 2) == 1
    finally:
        release.set()
        await bus.close()


async def test_join_that_swallows_cancellation_ends_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exit_codes: asyncio.Queue[int] = asyncio.Queue()
    release = asyncio.Event()

    async def connect(call: int) -> None:
        return None

    async def hang_join(self: EventBusKafka, **kwargs: object) -> AsyncMock:
        await swallow_cancellation_until(release)
        return AsyncMock()

    monkeypatch.setattr(EventBusKafka, "start", kafka_start(connect))
    monkeypatch.setattr(EventBusKafka, "subscribe", hang_join)
    bus = make_bus(exit_codes)
    try:
        await bus.start()
        await bus.subscribe("a", group_id="g", on_message=AsyncMock())
        assert await asyncio.wait_for(exit_codes.get(), 2) == 1
    finally:
        release.set()
        await bus.close()


async def test_attempt_that_stops_on_cancellation_is_retried_not_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exit_codes: asyncio.Queue[int] = asyncio.Queue()
    third_connect = asyncio.Event()

    async def slow_once(call: int) -> None:
        if call == 2:
            await asyncio.sleep(10)
        third_connect.set()

    monkeypatch.setattr(EventBusKafka, "start", kafka_start(slow_once))
    bus = make_bus(exit_codes)
    try:
        await bus.start()
        await asyncio.wait_for(third_connect.wait(), 2)
        assert exit_codes.empty()
    finally:
        await bus.close()
