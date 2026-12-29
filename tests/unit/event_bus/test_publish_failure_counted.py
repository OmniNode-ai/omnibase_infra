# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A failed send is counted by topic and kind and shows in the bus health (OMN-28731)."""

from __future__ import annotations

import asyncio
import functools
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from aiokafka.errors import KafkaConnectionError, UnknownTopicOrPartitionError

from omnibase_infra.errors import InfraConnectionError, ProtocolConfigurationError
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.models.event_bus.model_publish_failure_limit_setting import (
    ModelPublishFailureLimitSetting,
)

pytestmark = pytest.mark.unit

TOPIC = "onex.evt.platform.publish-failure-probe.v1"
OTHER = "onex.evt.platform.publish-failure-other.v1"


def _producer() -> AsyncMock:
    producer = AsyncMock()
    producer._closed = False
    return producer


def _acked() -> asyncio.Future[object]:
    future: asyncio.Future[object] = asyncio.get_running_loop().create_future()
    future.set_result(SimpleNamespace(topic=TOPIC, partition=0, offset=1))
    return future


@pytest.fixture
async def bus() -> AsyncIterator[EventBusKafka]:
    with patch(
        "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
        return_value=_producer(),
    ):
        event_bus = EventBusKafka(
            config=ModelKafkaEventBusConfig(
                bootstrap_servers="localhost:9092",
                environment="test",
                max_retry_attempts=0,
                circuit_breaker_threshold=100,
            )
        )
        await event_bus.start()
        yield event_bus
        await event_bus.close()


async def _fail(event_bus: EventBusKafka, error: Exception, topic: str = TOPIC) -> None:
    event_bus._producer.send = AsyncMock(side_effect=error)
    with pytest.raises((InfraConnectionError, ProtocolConfigurationError)):
        await event_bus.publish(topic, None, b"{}")


async def test_each_failed_send_is_counted_by_topic_and_kind(
    bus: EventBusKafka,
) -> None:
    await _fail(bus, KafkaConnectionError())
    await _fail(bus, UnknownTopicOrPartitionError())
    await _fail(bus, KafkaConnectionError(), OTHER)

    publish = (await bus.health_check())["publish"]

    assert publish["failed_sends"] == {
        TOPIC: {"KafkaConnectionError": 1, "UnknownTopicOrPartitionError": 1},
        OTHER: {"KafkaConnectionError": 1},
    }
    assert publish["status"] == "healthy"


async def test_repeated_failures_name_the_publish_part_degraded(
    bus: EventBusKafka,
) -> None:
    for _ in range(3):
        await _fail(bus, KafkaConnectionError())

    health = await bus.health_check()

    assert health["degraded"] is True
    assert health["publish"]["status"] == "degraded"
    assert health["publish"]["degraded_topics"] == [TOPIC]
    assert health["publish"]["degraded_after"] == 3


async def test_a_sent_record_ends_the_run_of_failures_and_keeps_the_count(
    bus: EventBusKafka,
) -> None:
    for _ in range(3):
        await _fail(bus, KafkaConnectionError())
    bus._producer.send = AsyncMock(return_value=_acked())
    await bus.publish(TOPIC, None, b"{}")

    health = await bus.health_check()

    assert health["degraded"] is False
    assert health["publish"]["status"] == "healthy"
    assert health["publish"]["failed_sends"][TOPIC] == {"KafkaConnectionError": 3}


class _Store:
    async def read_current(self, overlay_id: str) -> object:
        assert overlay_id == "runtime_publish_failure_limit"
        return {"document": {"degraded_after": 1}}


async def test_the_limit_is_read_from_the_settings_store() -> None:
    stored = functools.partial(ModelPublishFailureLimitSetting.read, store=_Store())
    with (
        patch.object(ModelPublishFailureLimitSetting, "read", stored),
        patch(
            "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
            return_value=_producer(),
        ),
    ):
        event_bus = EventBusKafka(
            config=ModelKafkaEventBusConfig(
                bootstrap_servers="localhost:9092",
                environment="test",
                max_retry_attempts=0,
            )
        )
        await event_bus.start()
        await _fail(event_bus, KafkaConnectionError())

        health = await event_bus.health_check()
        await event_bus.close()

    assert health["publish"]["degraded_after"] == 1
    assert health["publish"]["status"] == "degraded"


async def test_a_dead_letter_send_that_fails_is_counted(bus: EventBusKafka) -> None:
    bus._producer.send_and_wait = AsyncMock(side_effect=KafkaConnectionError())
    message = ModelEventMessage(
        topic=TOPIC,
        value=b"{}",
        headers={
            "source": "test",
            "event_type": "test.event",
            "timestamp": "2026-01-01T00:00:00Z",
        },
    )

    published = await bus._publish_to_dlq(
        original_topic=TOPIC,
        failed_message=message,
        error=ValueError("handler failed"),
        correlation_id=message.headers.correlation_id,
        consumer_group="test-group",
    )

    assert published is False
    failed = (await bus.health_check())["publish"]["failed_sends"]
    assert [kinds for topic, kinds in failed.items() if "dlq" in topic]
