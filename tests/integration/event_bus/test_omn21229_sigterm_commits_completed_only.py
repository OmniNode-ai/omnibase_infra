# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-21229 AC3 on a real broker: SIGTERM with a fetched batch in flight.

A runtime process holding a fetched batch of five records is sent SIGTERM. It
must commit exactly the records whose callbacks returned, start no further
callback, and leave every other record to be delivered to the next process.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import uuid
from collections.abc import Callable, Coroutine
from pathlib import Path

import pytest
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from aiokafka.structs import TopicPartition

from tests.helpers.service_env import require_service_env

pytestmark = [pytest.mark.integration, pytest.mark.kafka]

RECORDS = 5
HELPER = Path(__file__).with_name("omn21229_sigterm_runtime.py")


@pytest.fixture(autouse=True, scope="module")
def _require_kafka() -> None:
    require_service_env(
        opt_in="KAFKA_INTEGRATION_TESTS",
        endpoint="KAFKA_BOOTSTRAP_SERVERS",
        workflow=".github/workflows/ci.yml (service-integration-suites)",
        service="Kafka/Redpanda",
    )


@pytest.fixture
def bootstrap() -> str:
    return os.environ["KAFKA_BOOTSTRAP_SERVERS"]


@pytest.fixture
async def topic(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
    bootstrap: str,
) -> str:
    name = await ensure_test_topic(
        f"onex.evt.omnimarket.omn21229-sigterm-{uuid.uuid4().hex[:10]}.v1", 1
    )
    producer = AIOKafkaProducer(bootstrap_servers=bootstrap)
    await producer.start()
    try:
        for index in range(RECORDS):
            await producer.send_and_wait(
                name, b'{"payload": "omn21229"}', key=str(index).encode()
            )
    finally:
        await producer.stop()
    return name


def _offsets(lines: list[str], event: str) -> list[int]:
    return sorted(int(x.split("=")[1]) for x in lines if x.startswith(f"{event}="))


async def _run_until_terminated(
    bootstrap: str,
    topic: str,
    group: str,
    args: tuple[str, ...],
    signal_after: str | None,
) -> tuple[list[str], str]:
    """Run the runtime; SIGTERM it once ``signal_after`` is printed."""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        str(HELPER),
        bootstrap,
        topic,
        group,
        *args,
        stdout=asyncio.subprocess.PIPE,
        env={**os.environ, "KAFKA_BROKER_ALLOWLIST": bootstrap},
    )
    assert process.stdout is not None
    seen: list[str] = []
    try:
        async with asyncio.timeout(90):
            while signal_after is not None and signal_after not in seen:
                line = (await process.stdout.readline()).decode().strip()
                assert line, f"the runtime exited before {signal_after}: {seen}"
                seen.append(line)
            if signal_after is not None:
                process.send_signal(signal.SIGTERM)
            rest = (await process.stdout.read()).decode().split()
            await process.wait()
    finally:
        if process.returncode is None:
            process.kill()
    seen.extend(rest)
    assert process.returncode == 0, seen
    consumer_group = next(x for x in seen if x.startswith("group=")).split("=", 1)[1]
    return seen, consumer_group


async def _committed(bootstrap: str, topic: str, consumer_group: str) -> int | None:
    reader = AIOKafkaConsumer(
        bootstrap_servers=bootstrap, group_id=consumer_group, enable_auto_commit=False
    )
    await reader.start()
    try:
        return await reader.committed(TopicPartition(topic, 0))
    finally:
        await reader.stop()


async def _assert_commit_and_redelivery(
    bootstrap: str,
    topic: str,
    group: str,
    seen: list[str],
    consumer_group: str,
    completed: list[int],
) -> None:
    assert _offsets(seen, "completed") == completed, seen
    committed = await _committed(bootstrap, topic, consumer_group)
    assert committed == len(completed), (
        f"committed offset {committed} is not the {len(completed)} completed "
        f"records: {seen}"
    )
    again, _ = await _run_until_terminated(
        bootstrap, topic, group, ("0.05",), f"completed={RECORDS - 1}"
    )
    assert _offsets(again, "completed") == list(range(len(completed), RECORDS)), again


def _group() -> str:
    return f"omn21229.{uuid.uuid4().hex[:8]}.consume.v1"


@pytest.mark.asyncio
async def test_record_unfinished_at_the_drain_bound_is_delivered_again(
    bootstrap: str, topic: str
) -> None:
    group = _group()
    seen, consumer_group = await _run_until_terminated(
        bootstrap, topic, group, ("0.1,60", "1", "2.0", "0.5"), "started=1"
    )
    await _assert_commit_and_redelivery(
        bootstrap, topic, group, seen, consumer_group, [0]
    )


@pytest.mark.asyncio
async def test_sigterm_before_dispatch_does_not_commit_the_record(
    bootstrap: str, topic: str
) -> None:
    group = _group()
    seen, consumer_group = await _run_until_terminated(
        bootstrap, topic, group, ("0.1", "1", "20.0", "3.0", "1"), None
    )
    assert _offsets(seen, "started") == [0], seen
    await _assert_commit_and_redelivery(
        bootstrap, topic, group, seen, consumer_group, [0]
    )


@pytest.mark.asyncio
async def test_sigterm_on_a_concurrent_subscription_starts_no_further_callback(
    bootstrap: str, topic: str
) -> None:
    group = _group()
    seen, consumer_group = await _run_until_terminated(
        bootstrap, topic, group, ("1.5,2.5", "2", "20.0", "0.3"), "started=1"
    )
    assert _offsets(seen, "started") == [0, 1], f"a callback began late: {seen}"
    await _assert_commit_and_redelivery(
        bootstrap, topic, group, seen, consumer_group, [0, 1]
    )
