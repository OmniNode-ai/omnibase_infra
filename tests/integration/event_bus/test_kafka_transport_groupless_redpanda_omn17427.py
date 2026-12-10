# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-17427 (L4): a groupless ``KafkaTransport`` reads a post-start publish on a real broker.

The unit file pins that ``group=None`` reaches the client and that no priming fetch is made.
This file runs it on Redpanda: the consumer joins no group, so ``start`` returns without a
rebalance, and a record published after ``start`` returns is the one the first poll reads
(positions were resolved before ``start`` returned, so the publish cannot land before them).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable, Coroutine

import pytest
from aiokafka import AIOKafkaProducer

from omnibase_infra.event_bus.kafka_transport import KafkaTransport
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from tests.helpers.service_env import require_service_env

pytestmark = [pytest.mark.integration, pytest.mark.kafka]


@pytest.fixture(autouse=True, scope="module")
def _require_kafka() -> None:
    require_service_env(
        opt_in="KAFKA_INTEGRATION_TESTS",
        endpoint="KAFKA_BOOTSTRAP_SERVERS",
        workflow=".github/workflows/ci.yml (service-integration-suites)",
        service="Kafka/Redpanda",
    )


async def test_groupless_transport_reads_a_record_published_after_start(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
) -> None:
    bootstrap = os.environ["KAFKA_BOOTSTRAP_SERVERS"]
    topic = await ensure_test_topic(
        f"onex.evt.omnimarket.omn17427-groupless-{uuid.uuid4().hex[:10]}.v1", 1
    )
    transport = KafkaTransport(
        config=ModelKafkaEventBusConfig(bootstrap_servers=bootstrap),
        group=None,
        topics=(topic,),
        auto_offset_reset="latest",
    )
    await transport.start()
    try:
        assert transport.has_group_membership()
        producer = AIOKafkaProducer(bootstrap_servers=bootstrap)
        await producer.start()
        try:
            envelope = {
                "event_type": topic,
                "payload": {"n": 1},
                "correlation_id": str(uuid.uuid4()),
            }
            await producer.send_and_wait(topic, json.dumps(envelope).encode(), key=b"k")
        finally:
            await producer.stop()
        deadline = time.monotonic() + 15
        polled: list[object] = []
        while not polled and time.monotonic() < deadline:
            polled = list(await transport.poll(max_messages=1, timeout_ms=1000))
        assert len(polled) == 1
    finally:
        await transport.close()
