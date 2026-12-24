# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19260 on a real broker: how a record whose reader ends is delivered again.

The unit file drives the serial batch path against a fake broker. Here two
reader processes end inside the dispatch of one record, and the broker's group
coordinator is what keeps the count between them. The third process must not
dispatch that record: it dead-letters it and goes on to the next one.

The other cases are a redeploy: the reader gets SIGTERM, or is killed, while its
handler is still working after the drain. The committed offset is read from the
broker once the process is gone.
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
from aiokafka.admin import AIOKafkaAdminClient
from aiokafka.structs import TopicPartition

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


class _Redeploy:
    """One record, a reader that ends under it, and a reader that comes after."""

    def __init__(self, args: tuple[str, ...], record: Path, value: str) -> None:
        self.args, self.record, self.value = args, record, value

    @property
    def wrote(self) -> int:
        return _lines(self.record).count(f"wrote {self.value}")

    async def run(
        self,
        hold: str,
        *flags: str,
        until: Callable[[], bool],
        end: signal.Signals,
    ) -> int:
        reader = _start_reader(*self.args, hold, *flags)
        try:
            async with asyncio.timeout(90):
                while not until():
                    assert reader.poll() is None, "the reader process ended early"
                    await asyncio.sleep(0.1)
            await asyncio.sleep(1.0)  # The slow dispatch is marked by now.
            reader.send_signal(end)
            return await asyncio.to_thread(reader.wait, 60)
        finally:
            await _reap(reader)

    async def committed(self) -> int:
        """The offset the broker holds for this group, 0 when it holds none."""
        bootstrap, topic, _, group_id, _ = self.args
        admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap)
        await admin.start()
        try:
            [group] = [
                name
                for name, *_ in await admin.list_consumer_groups()
                if name.startswith(group_id)
            ]
            offsets = await admin.list_consumer_group_offsets(group)
        finally:
            await admin.close()
        stored = offsets.get(TopicPartition(topic, 0))
        return 0 if stored is None else max(stored.offset, 0)


async def _redeploy(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
    tmp_path: Path,
    kind: str,
) -> _Redeploy:
    bootstrap = os.environ["KAFKA_BOOTSTRAP_SERVERS"]
    run = uuid.uuid4().hex[:10]
    topic = await ensure_test_topic(f"onex.evt.test.omn19260-stop-{run}.v1", 1)
    dead_letter_topic = await ensure_test_topic(f"test-dlq.omn19260-stop.{run}", 1)
    record = tmp_path / "dispatched.txt"
    group_id = f"test.omnibase-infra.omn19260-stop.consume.v1.{run}"
    value = f"{kind}-{run}"
    await _publish(bootstrap, topic, value)
    return _Redeploy(
        (bootstrap, topic, dead_letter_topic, group_id, str(record)), record, value
    )


@pytest.mark.asyncio
@pytest.mark.timeout(240)
@pytest.mark.parametrize("end", [signal.SIGTERM, signal.SIGKILL], ids=["stop", "kill"])
async def test_an_unsent_write_survives_the_end_of_its_reader(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
    tmp_path: Path,
    end: signal.Signals,
) -> None:
    case = await _redeploy(ensure_test_topic, tmp_path, "unsent")

    code = await case.run(
        "60", until=lambda: case.value in _lines(case.record), end=end
    )
    assert code == (0 if end is signal.SIGTERM else -signal.SIGKILL)
    assert case.wrote == 0
    assert await case.committed() == 0, "the record was acknowledged unhandled"

    await case.run("0", until=lambda: case.wrote > 0, end=signal.SIGTERM)
    assert _lines(case.record) == [case.value, case.value, f"wrote {case.value}"]
    assert await case.committed() == 1


@pytest.mark.asyncio
@pytest.mark.timeout(240)
async def test_a_declined_redelivery_does_not_repeat_a_write_that_was_sent(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
    tmp_path: Path,
) -> None:
    case = await _redeploy(ensure_test_topic, tmp_path, "sent")
    bootstrap, topic, dead_letter_topic, *_ = case.args

    code = await case.run(
        "60", "declined", until=lambda: case.wrote > 0, end=signal.SIGTERM
    )
    assert code == 0
    body = await _dead_letter(bootstrap, dead_letter_topic)
    assert body["failure_class"] == "redelivery_declined"
    assert await case.committed() == 1

    following = f"plain-{case.value}"
    await _publish(bootstrap, topic, following)
    await case.run(
        "60",
        "declined",
        until=lambda: following in _lines(case.record),
        end=signal.SIGTERM,
    )
    assert case.wrote == 1, "the outside write was repeated"
