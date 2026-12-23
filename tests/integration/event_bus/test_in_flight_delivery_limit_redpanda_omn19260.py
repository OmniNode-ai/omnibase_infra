# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19260 AC6 on a real broker: a record that kills its reader is bounded.

The unit file drives the serial batch path against a fake broker. Here two
reader processes end inside the dispatch of one record, and the broker's group
coordinator is what keeps the count between them. The third process must not
dispatch that record: it dead-letters it and goes on to the next one.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import uuid
from collections.abc import Callable, Coroutine
from pathlib import Path

import pytest
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer

from tests.helpers.service_env import require_service_env

from .omn19260_dying_reader import EXIT_POISONED

pytestmark = [pytest.mark.integration, pytest.mark.kafka]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_READER = "tests.integration.event_bus.omn19260_dying_reader"


@pytest.fixture(autouse=True, scope="module")
def _require_kafka() -> None:
    require_service_env(
        opt_in="KAFKA_INTEGRATION_TESTS",
        endpoint="KAFKA_BOOTSTRAP_SERVERS",
        workflow=".github/workflows/ci.yml (service-integration-suites)",
        service="Kafka/Redpanda",
    )


def _start_reader(*args: str) -> subprocess.Popen[bytes]:
    # Its own process group, so the reap below takes anything it spawned (OMN-16995).
    return subprocess.Popen(
        [sys.executable, "-m", _READER, *args],
        cwd=_REPO_ROOT,
        env=dict(os.environ),
        start_new_session=True,
    )


async def _reap(reader: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(reader.pid, signal.SIGKILL)
    await asyncio.to_thread(reader.wait, 30)


def _lines(record: Path) -> list[str]:
    return record.read_text(encoding="utf-8").splitlines() if record.exists() else []


async def _publish(bootstrap: str, topic: str, value: str) -> None:
    producer = AIOKafkaProducer(bootstrap_servers=bootstrap)
    await producer.start()
    try:
        await producer.send_and_wait(topic, value.encode(), partition=0)
    finally:
        await producer.stop()


async def _dead_letter(bootstrap: str, topic: str) -> dict[str, object]:
    consumer = AIOKafkaConsumer(
        topic, bootstrap_servers=bootstrap, auto_offset_reset="earliest"
    )
    await consumer.start()
    try:
        message = await asyncio.wait_for(consumer.getone(), timeout=60)
    finally:
        await consumer.stop()
    body: dict[str, object] = json.loads(message.value)
    return body


@pytest.mark.asyncio
@pytest.mark.timeout(240)
async def test_third_reader_process_dead_letters_the_record_that_killed_two(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
    tmp_path: Path,
) -> None:
    bootstrap = os.environ["KAFKA_BOOTSTRAP_SERVERS"]
    run = uuid.uuid4().hex[:10]
    topic = await ensure_test_topic(f"onex.evt.test.omn19260-poison-{run}.v1", 1)
    dead_letter_topic = await ensure_test_topic(f"test-dlq.omn19260.{run}", 1)
    group_id = f"test.omnibase-infra.omn19260.consume.v1.{run}"
    record = tmp_path / "dispatched.txt"
    args = (bootstrap, topic, dead_letter_topic, group_id, str(record))
    poison, following = f"poison-{run}", f"following-{run}"

    await _publish(bootstrap, topic, poison)
    for _ in range(2):
        reader = _start_reader(*args)
        try:
            assert await asyncio.to_thread(reader.wait, 90) == EXIT_POISONED
        finally:
            await _reap(reader)
    assert _lines(record) == [poison, poison]

    await _publish(bootstrap, topic, following)
    third = _start_reader(*args)
    try:
        async with asyncio.timeout(90):
            while following not in _lines(record):
                assert third.poll() is None, "the third reader process ended"
                await asyncio.sleep(0.2)
        body = await _dead_letter(bootstrap, dead_letter_topic)
    finally:
        await _reap(third)

    assert _lines(record) == [poison, poison, following], (
        "the record was dispatched a third time"
    )
    assert body["failure_class"] == "in_flight_delivery_exhausted"
