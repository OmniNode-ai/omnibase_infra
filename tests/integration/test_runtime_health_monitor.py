# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Integration tests for ServiceRuntimeHealthMonitor (OMN-8623).

Verifies that the monitor can:
1. Run a single health check cycle against a live Kafka broker
2. Emit an event to the runtime-health-check topic
3. Produce a correctly-structured event with all required fields

Requires: running Kafka/Redpanda broker on localhost:19092.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import AsyncGenerator
from types import SimpleNamespace

import pytest
from aiokafka import AIOKafkaConsumer

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config.model_kafka_event_bus_config import (
    ModelKafkaEventBusConfig,
)
from omnibase_infra.models.health.model_runtime_health_check_event import (
    ModelRuntimeHealthCheckEvent,
)
from omnibase_infra.services.service_runtime_health_monitor import (
    ServiceRuntimeHealthMonitor,
    _list_consumer_group_snapshots,
)
from omnibase_infra.topics import topic_keys
from omnibase_infra.topics.service_topic_registry import ServiceTopicRegistry
from tests.helpers.consumer_attach_caller_args import monitor_args

pytestmark = [
    pytest.mark.integration,
    pytest.mark.kafka,
]

BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092")
HEALTH_TOPIC = ServiceTopicRegistry.from_defaults().resolve(
    topic_keys.RUNTIME_HEALTH_CHECK
)


@pytest.fixture
async def kafka_consumer() -> AsyncGenerator[AIOKafkaConsumer, None]:
    """Create a transient Kafka consumer subscribed to the health topic."""
    consumer = AIOKafkaConsumer(
        HEALTH_TOPIC,
        bootstrap_servers=BOOTSTRAP_SERVERS,
        auto_offset_reset="latest",
        group_id=f"test-runtime-health-monitor-{uuid.uuid4().hex}",
        enable_auto_commit=False,
    )
    await consumer.start()
    # Seek to end so we only see events produced during this test
    await consumer.seek_to_end()
    try:
        yield consumer
    finally:
        await consumer.stop()


@pytest.mark.asyncio
async def test_run_once_returns_event() -> None:
    """run_once() must return a valid ModelRuntimeHealthCheckEvent."""
    monitor = ServiceRuntimeHealthMonitor(
        **monitor_args(),
        bootstrap_servers=BOOTSTRAP_SERVERS,
    )
    event = await monitor.run_once()

    assert isinstance(event, ModelRuntimeHealthCheckEvent)
    assert event.status in ("HEALTHY", "DEGRADED", "CRITICAL")
    assert event.contract_count >= 0
    assert event.consumer_group_count >= 0
    assert event.correlation_id is not None
    assert event.timestamp is not None


@pytest.mark.asyncio
async def test_run_once_emits_to_kafka(kafka_consumer: AIOKafkaConsumer) -> None:
    """run_once() must publish a health-check event to the Kafka topic."""
    config = ModelKafkaEventBusConfig(
        bootstrap_servers=BOOTSTRAP_SERVERS,
        environment="integration-test",
    )
    bus = EventBusKafka(config=config)
    await bus.start()
    try:
        monitor = ServiceRuntimeHealthMonitor(
            **monitor_args(),
            event_bus=bus,
            bootstrap_servers=BOOTSTRAP_SERVERS,
            # The default 120s boot grace (OMN-9551) suppresses every emit made
            # right after construction; this test needs the first emit to land.
            boot_grace_seconds=0.0,
        )
        await monitor.run_once()

        # Give broker a moment to deliver the message
        record = None
        try:
            records = await asyncio.wait_for(
                kafka_consumer.getmany(timeout_ms=5000, max_records=1),
                timeout=10.0,
            )
            for _tp, msgs in records.items():
                if msgs:
                    record = msgs[0]
                    break
        except TimeoutError:
            # Timeout means no message arrived within the window.
            # record stays None and the assertion below fails with a clear message.
            pass

        assert record is not None, "Expected health-check event on Kafka topic"
        # The monitor publishes a ModelEventEnvelope; the health event is its payload.
        envelope = json.loads(record.value)
        assert envelope["event_type"] == "runtime-health-check"
        payload = envelope["payload"]
        assert payload["status"] in ("HEALTHY", "DEGRADED", "CRITICAL")
    finally:
        await bus.close()


def test_confluent_group_listing_ignores_binary_member_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integration boundary: group state listing must not decode member metadata."""

    class FakeGroupListFuture:
        def result(self, timeout: float):
            assert timeout >= 1.0
            return SimpleNamespace(
                errors=[],
                valid=[
                    SimpleNamespace(
                        group_id="onex-runtime-main",
                        state=SimpleNamespace(name="STABLE"),
                        member_metadata=b"\x80\x01not-utf8",
                    )
                ],
            )

    class FakeAdminClient:
        def __init__(self, config: dict[str, object]) -> None:
            assert config["bootstrap.servers"] == BOOTSTRAP_SERVERS

        def list_consumer_groups(self, request_timeout: float):
            assert request_timeout >= 1.0
            return FakeGroupListFuture()

    monkeypatch.setattr("confluent_kafka.admin.AdminClient", FakeAdminClient)

    snapshots = _list_consumer_group_snapshots(BOOTSTRAP_SERVERS, 5000)

    assert len(snapshots) == 1
    assert snapshots[0].group_id == "onex-runtime-main"
    assert snapshots[0].state == "STABLE"
