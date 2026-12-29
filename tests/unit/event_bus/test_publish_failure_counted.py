# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A failed send is counted by topic and kind and shows in the bus health (OMN-28731)."""

from __future__ import annotations

import asyncio
import functools
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from aiokafka.errors import KafkaConnectionError, UnknownTopicOrPartitionError
from pydantic import ValidationError

from omnibase_infra.errors import (
    InfraConnectionError,
    InfraTimeoutError,
    InfraUnavailableError,
    ProtocolConfigurationError,
)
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


async def _dead_letter(event_bus: EventBusKafka) -> bool:
    """Send one record a handler refused with ``ValueError`` to the dead letter."""
    message = ModelEventMessage(
        topic=TOPIC,
        value=b"{}",
        headers={
            "source": "test",
            "event_type": "test.event",
            "timestamp": "2026-01-01T00:00:00Z",
        },
    )
    return await event_bus._publish_to_dlq(
        original_topic=TOPIC,
        failed_message=message,
        error=ValueError("handler failed"),
        correlation_id=message.headers.correlation_id,
        consumer_group="test-group",
    )


@pytest.mark.parametrize(
    "send_error", [KafkaConnectionError, UnknownTopicOrPartitionError]
)
async def test_a_failed_dead_letter_send_is_counted_under_the_send_error_kind(
    bus: EventBusKafka, send_error: type[Exception]
) -> None:
    bus._producer.send_and_wait = AsyncMock(side_effect=send_error())

    assert await _dead_letter(bus) is False

    failed = (await bus.health_check())["publish"]["failed_sends"]
    assert failed == {bus._resolve_dlq_topic(): {send_error.__name__: 1}}


async def test_a_sent_dead_letter_record_is_not_counted_and_ends_the_run(
    bus: EventBusKafka,
) -> None:
    bus._producer.send_and_wait = AsyncMock()
    assert await _dead_letter(bus) is True
    assert (await bus.health_check())["publish"]["failed_sends"] == {}

    bus._producer.send_and_wait = AsyncMock(side_effect=KafkaConnectionError())
    for _ in range(3):
        await _dead_letter(bus)
    assert (await bus.health_check())["publish"]["status"] == "degraded"
    bus._producer.send_and_wait = AsyncMock()
    await _dead_letter(bus)

    publish = (await bus.health_check())["publish"]
    assert publish["status"] == "healthy"
    assert publish["failed_sends"] == {
        bus._resolve_dlq_topic(): {"KafkaConnectionError": 3}
    }


async def test_a_send_the_caller_cancels_is_counted(bus: EventBusKafka) -> None:
    sending = asyncio.Event()

    async def _never_acked(*_args: object, **_kwargs: object) -> None:
        sending.set()
        await asyncio.Event().wait()

    bus._producer.send = _never_acked
    publish = asyncio.create_task(bus.publish(TOPIC, None, b"{}"))
    await asyncio.wait_for(sending.wait(), timeout=5)
    publish.cancel()
    with pytest.raises(asyncio.CancelledError):
        await publish

    failed = (await bus.health_check())["publish"]["failed_sends"]
    assert failed == {TOPIC: {"CancelledError": 1}}


async def test_a_send_the_open_circuit_breaker_refuses_is_counted() -> None:
    with patch(
        "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
        return_value=_producer(),
    ):
        event_bus = EventBusKafka(
            config=ModelKafkaEventBusConfig(
                bootstrap_servers="localhost:9092",
                environment="test",
                max_retry_attempts=0,
                circuit_breaker_threshold=1,
            )
        )
        await event_bus.start()
        await _fail(event_bus, KafkaConnectionError())
        send = AsyncMock()
        event_bus._producer.send = send
        with pytest.raises(InfraUnavailableError):
            await event_bus.publish(TOPIC, None, b"{}")

        health = await event_bus.health_check()
        await event_bus.close()

    send.assert_not_called()
    assert health["publish"]["failed_sends"] == {
        TOPIC: {"KafkaConnectionError": 1, "InfraUnavailableError": 1}
    }


async def test_degraded_topics_are_listed_in_name_order(bus: EventBusKafka) -> None:
    for topic in (TOPIC, OTHER):
        for _ in range(3):
            await _fail(bus, KafkaConnectionError(), topic)

    publish = (await bus.health_check())["publish"]

    assert publish["degraded_topics"] == [OTHER, TOPIC]


def test_a_limit_below_one_failure_is_refused() -> None:
    with pytest.raises(ValidationError):
        ModelPublishFailureLimitSetting(degraded_after=0)


async def test_a_closed_producer_is_not_healthy(bus: EventBusKafka) -> None:
    bus._producer._closed = True

    assert (await bus.health_check())["healthy"] is False


async def test_a_producer_recreation_that_times_out_raises_a_timeout(
    bus: EventBusKafka,
) -> None:
    bus._producer.start = AsyncMock(side_effect=TimeoutError())
    bus._producer = None

    async with bus._producer_lock:
        with pytest.raises(InfraTimeoutError):
            await bus._ensure_producer(uuid4())
