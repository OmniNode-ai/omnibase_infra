# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-23906: a concurrent handler ends its reply read on a real broker.

The unit file runs this on fake consumers. Here the command subscription and
the per-request reply group are real Redpanda consumers: the handler publishes,
takes its reply and awaits ``unsubscribe()`` from inside its own record task.
Before the fix it then waited on itself until the dispatch deadline.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import Callable, Coroutine

import pytest

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from tests.helpers.service_env import require_service_env

from .conftest import BUS_TEST_ENVIRONMENT

pytestmark = [pytest.mark.integration, pytest.mark.kafka]

#: Far below the 600 s drain bound: a self-wait cannot finish inside it.
RETURN_WITHIN_SECONDS = 45.0


@pytest.fixture(autouse=True, scope="module")
def _require_kafka() -> None:
    require_service_env(
        opt_in="KAFKA_INTEGRATION_TESTS",
        endpoint="KAFKA_BOOTSTRAP_SERVERS",
        workflow=".github/workflows/ci.yml (service-integration-suites)",
        service="Kafka/Redpanda",
    )


@pytest.mark.asyncio
async def test_concurrent_handler_ends_its_reply_read_on_a_real_broker(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
) -> None:
    suffix = uuid.uuid4().hex[:10]
    command = await ensure_test_topic(
        f"onex.cmd.omnimarket.omn23906-command-{suffix}.v1", 1
    )
    reply = await ensure_test_topic(
        f"onex.evt.omnimarket.omn23906-reply-{suffix}.v1", 1
    )
    command_group = f"test.omnimarket.omn23906.command-{suffix}.consume.v1"
    reply_group = f"test-reply-omn23906-{suffix}"
    bus = EventBusKafka(
        config=ModelKafkaEventBusConfig(
            bootstrap_servers=os.environ["KAFKA_BOOTSTRAP_SERVERS"],
            environment=BUS_TEST_ENVIRONMENT,
            timeout_seconds=30,
        )
    )
    await bus.start()
    returned = asyncio.Event()

    async def _on_command(_message: ModelEventMessage) -> None:
        queue: asyncio.Queue[ModelEventMessage] = asyncio.Queue()
        unsubscribe = await bus.subscribe(
            reply,
            group_id=reply_group,
            on_message=queue.put,
            auto_offset_reset="earliest",
        )
        try:
            await bus.publish(reply, None, b'{"payload": "ok"}')
            await asyncio.wait_for(queue.get(), timeout=30)
        finally:
            await unsubscribe()
        returned.set()

    try:
        bus.declare_consume_concurrency(
            topic=command, group_id=command_group, max_in_flight_records=4
        )
        await bus.subscribe(
            command,
            group_id=command_group,
            on_message=_on_command,
            auto_offset_reset="earliest",
        )
        await bus.publish(command, None, b'{"payload": "go"}')
        await asyncio.wait_for(returned.wait(), RETURN_WITHIN_SECONDS)
        reading = [
            topic_name for topic_name, _ in bus._group_consumers if topic_name == reply
        ]
    finally:
        # Without the fix the handler still waits on itself: cancel the
        # dispatch so close() does not sit out its drain window.
        for dispatch in list(bus._live_dispatches):
            dispatch.cancel()
        await bus.close()

    assert reading == [], "the reply consumer was not stopped"
