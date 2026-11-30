# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A slow group join on subscribe() is retried, not fatal (OMN-24562).

Recorded 2026-11-29 on the dev runtime: the Pattern B broker consumer's group join took
34 s against the 30 s start budget (host load1 23.6 on 32 cpu); subscribe() raised on the
first ``InfraTimeoutError`` and the runtime exited, where ``start_consuming()`` already
retried a transient start failure ``consumer_start_max_retries`` times.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from omnibase_infra.enums import EnumInfraTransportType
from omnibase_infra.errors import InfraTimeoutError, ModelTimeoutErrorContext
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig

pytestmark = pytest.mark.unit

TOPIC = "onex.cmd.omnimarket.pattern-b-dispatch.v1"
GROUP = "test.omnimarket.omn24562.consume.v1"
RETRIES = 3


def _config() -> ModelKafkaEventBusConfig:
    return ModelKafkaEventBusConfig(
        bootstrap_servers="localhost:9092",
        environment="dev",
        dead_letter_topic="dlq-events",
        consumer_start_max_retries=RETRIES,
    )


def _producer() -> AsyncMock:
    producer = AsyncMock()
    producer._closed = False
    return producer


async def _callback(_message: ModelEventMessage) -> None:
    return None


def _starter(bus: EventBusKafka, fail_times: int, calls: list[int]) -> AsyncMock:
    async def _start(topic: str, group_id: str, **_: Any) -> None:
        calls.append(1)
        # The real start drops its pending reservation before it raises.
        bus._pending_consumer_keys.discard((topic, group_id))
        if len(calls) <= fail_times:
            raise InfraTimeoutError(
                "join outlasted the 30s start budget",
                context=ModelTimeoutErrorContext(
                    transport_type=EnumInfraTransportType.KAFKA,
                    operation="start_consumer",
                    timeout_seconds=30.0,
                ),
            )

    return AsyncMock(side_effect=_start)


@pytest.mark.asyncio
async def test_a_join_slower_than_the_start_budget_is_retried_on_subscribe() -> None:
    calls: list[int] = []
    with patch(
        "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
        return_value=_producer(),
    ):
        bus = EventBusKafka(config=_config())
        await bus.start()
        with patch.object(
            bus, "_start_consumer_for_topic_unlocked", _starter(bus, 1, calls)
        ):
            await bus.subscribe(TOPIC, group_id=GROUP, on_message=_callback)
    assert len(calls) == 2
    assert len(bus._subscribers[TOPIC]) == 1


@pytest.mark.asyncio
async def test_a_join_that_never_lands_fails_after_the_declared_retries() -> None:
    calls: list[int] = []
    with patch(
        "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
        return_value=_producer(),
    ):
        bus = EventBusKafka(config=_config())
        await bus.start()
        with patch.object(
            bus, "_start_consumer_for_topic_unlocked", _starter(bus, 99, calls)
        ):
            with pytest.raises(InfraTimeoutError):
                await bus.subscribe(TOPIC, group_id=GROUP, on_message=_callback)
    assert len(calls) == RETRIES + 1
    assert bus._subscribers.get(TOPIC, []) == []
