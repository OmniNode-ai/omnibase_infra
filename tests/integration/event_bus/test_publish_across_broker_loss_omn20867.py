# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The event sender across a broker loss, on a real broker (OMN-20867).

A private broker is stopped and started again under one running bus. A publish
made while it is away ends with an error inside the publish bound, the publishes
made after it is back arrive, and the producer the bus dropped is stopped to
the end.
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid

import pytest
from aiokafka import AIOKafkaConsumer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic

from omnibase_infra.errors import InfraConnectionError, InfraTimeoutError
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from tests.integration.event_bus.test_omn18296_restart_mid_delegation import (
    _docker,
    broker,
)

pytestmark = [pytest.mark.integration, pytest.mark.kafka]

__all__ = ["broker"]  # the throwaway-broker fixture, reused

PUBLISH_TIMEOUT_SECONDS = 5
# Two attempts of PUBLISH_TIMEOUT_SECONDS each, the backoff and slack. It stays
# under the client's 40 s request timeout, so only the bus can end the publish.
OUTAGE_BOUND_SECONDS = 30
RECOVERY_SECONDS = 90


def is_healthy(health: str) -> bool:
    """True when ``rpk cluster health`` output reports a healthy cluster."""
    return re.search(r"^Healthy:\s+true\b", health, re.MULTILINE) is not None


def _wait_healthy(container: str) -> None:
    deadline = time.monotonic() + RECOVERY_SECONDS
    while not is_healthy(
        health := _docker("exec", container, "rpk", "cluster", "health").stdout
    ):
        assert time.monotonic() < deadline, health
        time.sleep(1)


async def _values_on(bootstrap: str, topic: str, wanted: set[bytes]) -> set[bytes]:
    """Read ``topic`` from its start until ``wanted`` is seen or time runs out."""
    consumer = AIOKafkaConsumer(
        topic,
        bootstrap_servers=bootstrap,
        auto_offset_reset="earliest",
        enable_auto_commit=False,
    )
    await consumer.start()
    seen: set[bytes] = set()
    try:
        deadline = time.monotonic() + RECOVERY_SECONDS
        while not wanted <= seen and time.monotonic() < deadline:
            batches = await consumer.getmany(timeout_ms=500)
            seen.update(r.value for records in batches.values() for r in records)
    finally:
        await consumer.stop()
    return seen


@pytest.mark.asyncio
async def test_publish_ends_during_a_broker_loss_and_later_publishes_arrive(
    broker: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KAFKA_BROKER_ALLOWLIST", broker)
    port = broker.rsplit(":", 1)[1]
    container = _docker("ps", "--quiet", "--filter", f"publish={port}").stdout.strip()
    assert container, "the broker fixture's container was not found"
    assert "\n" not in container

    topic = f"onex.evt.omnimarket.omn20867-broker-loss-{uuid.uuid4().hex[:10]}.v1"
    admin = AIOKafkaAdminClient(bootstrap_servers=broker)
    await admin.start()
    try:
        await admin.create_topics([NewTopic(topic, 1, 1)])
    finally:
        await admin.close()

    bus = EventBusKafka(
        config=ModelKafkaEventBusConfig(
            bootstrap_servers=broker,
            environment="local",
            timeout_seconds=PUBLISH_TIMEOUT_SECONDS,
            max_retry_attempts=1,
            retry_backoff_base=0.1,
            circuit_breaker_threshold=100,
        )
    )
    await bus.start()
    during: asyncio.Task[object] | None = None
    try:
        await bus.publish(topic, None, b"before")
        dropped = bus._producer
        assert dropped is not None
        dropped_stopped = asyncio.Event()
        real_stop = dropped.stop

        async def _record_stop() -> None:
            await real_stop()
            dropped_stopped.set()

        monkeypatch.setattr(dropped, "stop", _record_stop)

        stopped = _docker("stop", container)
        assert stopped.returncode == 0, stopped.stderr

        during = asyncio.create_task(bus.publish(topic, None, b"during"))
        done, _ = await asyncio.wait({during}, timeout=OUTAGE_BOUND_SECONDS)
        assert done, "the publish was still waiting for the broker to come back"
        with pytest.raises((InfraTimeoutError, InfraConnectionError)):
            during.result()
        assert bus._producer is not dropped

        started = _docker("start", container)
        assert started.returncode == 0, started.stderr
        _wait_healthy(container)

        after = {f"after-{i}".encode() for i in range(3)}
        for value in sorted(after):
            await asyncio.wait_for(
                bus.publish(topic, None, value), OUTAGE_BOUND_SECONDS
            )
        arrived = await _values_on(broker, topic, after | {b"before"})
        assert after | {b"before"} <= arrived, arrived
        assert bus._producer is not dropped

        # Before close(): the dropped producer's own stop() has returned.
        await asyncio.wait_for(dropped_stopped.wait(), RECOVERY_SECONDS)
    finally:
        if during is not None and not during.done():
            during.cancel()
        # Bring the broker back first, so a failed assertion still closes.
        _docker("start", container)
        await asyncio.wait_for(bus.close(), RECOVERY_SECONDS)
