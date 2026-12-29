# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The member health answer names publish degraded after failed sends (OMN-28731)."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from aiokafka.errors import KafkaConnectionError

from omnibase_infra.errors import InfraConnectionError
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.runtime.runtime_host_process import RuntimeHostProcess
from tests.helpers.runtime_helpers import make_runtime_config

pytestmark = pytest.mark.integration

TOPIC = "onex.evt.platform.publish-failure-probe.v1"


async def test_member_health_reads_the_failed_sends_of_its_bus() -> None:
    producer = AsyncMock()
    producer._closed = False
    producer.send = AsyncMock(side_effect=KafkaConnectionError())
    with patch(
        "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
        return_value=producer,
    ):
        bus = EventBusKafka(
            config=ModelKafkaEventBusConfig(
                bootstrap_servers="localhost:9092",
                environment="test",
                max_retry_attempts=0,
                circuit_breaker_threshold=100,
            )
        )
        await bus.start()
        for _ in range(3):
            with pytest.raises(InfraConnectionError):
                await bus.publish(TOPIC, None, b"{}")

        member = RuntimeHostProcess(event_bus=bus, config=make_runtime_config())
        health = await member.health_check()
        await bus.close()

    assert health["event_bus"]["publish"]["status"] == "degraded"
    assert health["event_bus"]["publish"]["degraded_topics"] == [TOPIC]
    assert health["event_bus"]["publish"]["failed_sends"] == {
        TOPIC: {"KafkaConnectionError": 3}
    }
