# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19260 on a real broker: how a record whose reader ends is delivered again.

The unit file drives the serial batch path against a fake broker. Here two
reader processes end inside the dispatch of one record, and the broker's group
coordinator is what keeps the count between them. The third process must not
dispatch that record: it dead-letters it and goes on to the next one.

The ``second_run`` cases start from a contract file (OMN-28311): the loader and
the subscribe preflight tell the bus whether a record whose handler raised may
run again.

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


_PATHS = pytest.mark.parametrize(
    "path", [(), ("concurrent",)], ids=["serial", "concurrent"]
)


async def _until(reader: subprocess.Popen[bytes], seen: Callable[[], bool]) -> None:
    async with asyncio.timeout(90):
        while not seen():
            assert reader.poll() is None, "the reader process ended early"
            await asyncio.sleep(0.1)


async def _stop(reader: subprocess.Popen[bytes], end: signal.Signals) -> None:
    await asyncio.sleep(1.0)  # The slow dispatch is marked by now.
    reader.send_signal(end)
    await asyncio.to_thread(reader.wait, 60)


@_PATHS
@pytest.mark.asyncio
@pytest.mark.timeout(240)
async def test_a_record_every_stop_cuts_is_dead_lettered_at_the_limit(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
    tmp_path: Path,
    path: tuple[str, ...],
) -> None:
    case = await _redeploy(ensure_test_topic, tmp_path, "unsent")
    bootstrap, _, dead_letter_topic, *_ = case.args
    for stops in (1, 2):
        await case.run(
            "60",
            *path,
            until=lambda stops=stops: _lines(case.record).count(case.value) == stops,
            end=signal.SIGTERM,
        )

    third = _start_reader(*case.args, "60", *path)
    try:
        body = await _dead_letter(bootstrap, dead_letter_topic)
        await _stop(third, signal.SIGTERM)
    finally:
        await _reap(third)

    assert body["failure_class"] == "failed_delivery_exhausted"
    assert _lines(case.record) == [case.value, case.value]
    assert await case.committed() == 1


@pytest.mark.asyncio
@pytest.mark.timeout(240)
async def test_two_records_in_flight_at_a_stop_are_each_written_once(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
    tmp_path: Path,
) -> None:
    case = await _redeploy(ensure_test_topic, tmp_path, "unsent")
    bootstrap, topic, *_ = case.args
    second = f"unsent-second-{case.value}"
    await _publish(bootstrap, topic, second)

    await case.run(
        "60",
        "concurrent",
        until=lambda: {case.value, second} <= set(_lines(case.record)),
        end=signal.SIGTERM,
    )
    assert not [line for line in _lines(case.record) if line.startswith("wrote ")]
    assert await case.committed() == 0, "a cut record was acknowledged"

    after = _start_reader(*case.args, "0", "concurrent")
    try:
        await _until(
            after,
            lambda: {f"wrote {case.value}", f"wrote {second}"}
            <= set(_lines(case.record)),
        )
        await _stop(after, signal.SIGTERM)
    finally:
        await _reap(after)

    assert case.wrote == 1
    assert _lines(case.record).count(f"wrote {second}") == 1
    assert await case.committed() == 2


async def _records_in(bootstrap: str, topic: str) -> int:
    """How many records a one-partition topic of this run holds."""
    consumer = AIOKafkaConsumer(bootstrap_servers=bootstrap)
    await consumer.start()
    try:
        partition = TopicPartition(topic, 0)
        consumer.assign([partition])
        offsets = await consumer.end_offsets([partition])
    finally:
        await consumer.stop()
    return int(offsets[partition])


_SAYS_NOTHING = ""
_SAYS_FALSE = "descriptor:\n  idempotent: false\n"
_SAYS_TRUE = "descriptor:\n  idempotent: true\n"
_BLOCK_REFUSES = (
    "failed_delivery:\n  redeliver: false\n"
    "  reason: A second run posts a second comment.\n"
)
_BLOCK_ALLOWS = "failed_delivery:\n  redeliver: true\n"


def _planted_contract(tmp_path: Path, body: str) -> str:
    path = tmp_path / "contract.yaml"
    path.write_text("name: node_planted\n" + body, encoding="utf-8")
    return f"contract={path}"


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (_SAYS_NOTHING, "does not say descriptor.idempotent: true"),
        (_SAYS_FALSE, "says descriptor.idempotent: false"),
        (_SAYS_TRUE + _BLOCK_REFUSES, "A second run posts a second comment."),
    ],
    ids=["says_nothing", "says_false", "block_refuses_over_true"],
)
@pytest.mark.asyncio
@pytest.mark.timeout(240)
async def test_no_second_run_dead_letters_the_record_and_reads_on(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
    tmp_path: Path,
    body: str,
    reason: str,
) -> None:
    case = await _redeploy(ensure_test_topic, tmp_path, "raises")
    bootstrap, topic, dead_letter_topic, *_ = case.args
    following = f"following-{case.value}"
    await _publish(bootstrap, topic, following)

    reader = _start_reader(*case.args, "0", _planted_contract(tmp_path, body))
    try:
        await _until(reader, lambda: following in _lines(case.record))
        await _stop(reader, signal.SIGTERM)
    finally:
        await _reap(reader)

    assert _lines(case.record) == [case.value, following]
    letter = await _dead_letter(bootstrap, dead_letter_topic)
    assert letter["failure_class"] == "redelivery_declined"
    assert reason in str(letter["failure_reason"])
    assert await _records_in(bootstrap, dead_letter_topic) == 1
    assert await case.committed() == 2


@pytest.mark.parametrize(
    "body",
    [_SAYS_TRUE, _SAYS_FALSE + _BLOCK_ALLOWS],
    ids=["says_true", "block_allows_over_false"],
)
@pytest.mark.asyncio
@pytest.mark.timeout(240)
async def test_second_run_finishes_a_record_that_raised_once(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
    tmp_path: Path,
    body: str,
) -> None:
    case = await _redeploy(ensure_test_topic, tmp_path, "flaky")
    bootstrap, _, dead_letter_topic, *_ = case.args

    reader = _start_reader(*case.args, "0", _planted_contract(tmp_path, body))
    try:
        await _until(reader, lambda: case.wrote > 0)
        await _stop(reader, signal.SIGTERM)
    finally:
        await _reap(reader)

    assert _lines(case.record) == [case.value, case.value, f"wrote {case.value}"]
    assert await _records_in(bootstrap, dead_letter_topic) == 0
    assert await case.committed() == 1


class _Replicas:
    """Reader processes of one group, each with its own record of what it ran."""

    def __init__(self, args: tuple[str, ...], tmp_path: Path, path: tuple[str, ...]):
        self.bootstrap, self.topic, self.dead_letter_topic, self.group_id, _ = args
        self.tmp_path, self.path = tmp_path, path
        self.readers: dict[str, subprocess.Popen[bytes]] = {}

    def start(self, name: str, hold: str) -> None:
        self.readers[name] = _start_reader(
            self.bootstrap,
            self.topic,
            self.dead_letter_topic,
            self.group_id,
            str(self.tmp_path / name),
            hold,
            f"instance={name}-{self.group_id[-10:]}",
            *self.path,
        )

    def ran(self, name: str) -> list[str]:
        return _lines(self.tmp_path / name)

    async def until_ran(self, name: str, value: str) -> None:
        await _until(self.readers[name], lambda: value in self.ran(name))

    async def holder(self, value: str, *names: str) -> str:
        async with asyncio.timeout(90):
            while not (held := [n for n in names if value in self.ran(n)]):
                await asyncio.sleep(0.1)
        [name] = held
        return name

    async def stop(self, name: str, end: signal.Signals) -> None:
        await _stop(self.readers[name], end)

    async def reap(self) -> None:
        for reader in self.readers.values():
            await _reap(reader)


@_PATHS
@pytest.mark.parametrize("end", [signal.SIGTERM, signal.SIGKILL], ids=["stop", "kill"])
@pytest.mark.asyncio
@pytest.mark.timeout(240)
async def test_the_other_replica_delivers_what_a_stopped_one_held(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
    tmp_path: Path,
    end: signal.Signals,
    path: tuple[str, ...],
) -> None:
    case = await _redeploy(ensure_test_topic, tmp_path, "unsent")
    replicas = _Replicas(case.args, tmp_path, path)
    try:
        replicas.start("a", "8")
        replicas.start("b", "8")
        first = await replicas.holder(case.value, "a", "b")
        other = "b" if first == "a" else "a"
        await replicas.stop(first, end)
        await replicas.until_ran(other, f"wrote {case.value}")
        await replicas.stop(other, signal.SIGTERM)
    finally:
        await replicas.reap()

    assert replicas.ran(first) == [case.value]
    assert replicas.ran(other) == [case.value, f"wrote {case.value}"]


@_PATHS
@pytest.mark.asyncio
@pytest.mark.timeout(240)
async def test_the_count_follows_a_partition_back_to_a_replica_that_had_it(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
    tmp_path: Path,
    path: tuple[str, ...],
) -> None:
    case = await _redeploy(ensure_test_topic, tmp_path, "plain")
    replicas = _Replicas(case.args, tmp_path, path)
    held = f"unsent-{case.value}"
    try:
        # "z" reads alone first, then "a" joins and takes the one partition.
        replicas.start("z", "60")
        await replicas.until_ran("z", case.value)
        replicas.start("a", "60")
        async with asyncio.timeout(90):
            probe = 0
            while not replicas.ran("a"):
                probe += 1
                await _publish(replicas.bootstrap, replicas.topic, f"probe-{probe}")
                await asyncio.sleep(2.0)
        await asyncio.sleep(2.0)  # The probes are committed.

        await _publish(replicas.bootstrap, replicas.topic, held)
        await replicas.until_ran("a", held)
        await replicas.stop("a", signal.SIGTERM)  # The first cut.
        await replicas.until_ran("z", held)
        await replicas.stop("z", signal.SIGTERM)  # The second cut.

        replicas.start("next", "60")
        body = await _dead_letter(replicas.bootstrap, replicas.dead_letter_topic)
        await replicas.stop("next", signal.SIGTERM)
    finally:
        await replicas.reap()

    assert body["failure_class"] == "failed_delivery_exhausted"
    assert held not in replicas.ran("next"), "the record was delivered a third time"
