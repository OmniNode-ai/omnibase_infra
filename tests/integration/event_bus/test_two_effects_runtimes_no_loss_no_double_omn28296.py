# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Two copies of an effects runtime lose and double no command (OMN-28296).

A throwaway Redpanda and a throwaway Postgres, never a running lane. The old
copy (``omn28296_effects_runtime.py``) runs alone, commands keep arriving, a
second copy joins its consumer group, reads ready while the old one lives, and
the old one is stopped with SIGTERM while it works. Every command must then have
started once, finished once and published one completion.

The group changes at least twice: when the new copy joins and when the old
copy's static membership expires. A command run twice is reported with its
partition and offset, the copies that started it and the time from the SIGTERM,
beside the commits the old copy had refused.

Each command's work is shorter than the bus's default shutdown drain. A run that
outlasts the drain of the copy being stopped is not covered here.
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.event_bus.topic_constants import (
    derive_event_type_alias_for_topic,
)
from tests.integration.event_bus.test_omn18296_restart_mid_delegation import (
    broker,
)
from tests.integration.migrations.conftest import EphemeralPostgres, _docker_cluster

pytestmark = [pytest.mark.integration, pytest.mark.kafka]

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME = "tests.integration.event_bus.omn28296_effects_runtime"
WORK_SECONDS = 0.6
PUBLISH_EVERY_SECONDS = 0.5

__all__ = ["broker"]


@pytest.fixture
def store() -> Iterator[EphemeralPostgres]:
    """A private Postgres, removed afterwards."""
    yield from _docker_cluster()


class _Copy:
    """One runtime process."""

    def __init__(self, worker: str, argv: list[str], env: dict[str, str], tmp: Path):
        self.lines: list[str] = []
        self.log = tmp / f"{worker}.log"
        self.process = subprocess.Popen(
            [sys.executable, "-m", RUNTIME, *argv],
            cwd=REPO_ROOT,
            env={**env, "OMN28296_WORKER": worker},
            stdout=subprocess.PIPE,
            stderr=self.log.open("w"),
            text=True,
            start_new_session=True,
        )
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.lines.append(line.strip())

    def held(self) -> int:
        counts = [line for line in self.lines if line.startswith("held=")]
        return int(counts[-1].split("=")[1]) if counts else 0

    def kill(self) -> None:
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait(timeout=30)


async def _until(
    predicate: Callable[[], bool], what: str, copy: _Copy, seconds: float = 120.0
) -> None:
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, (
            f"never saw {what}: {copy.log.read_text()[-4000:]}"
        )
        await asyncio.sleep(0.05)


class _Load:
    """Commands published round the partitions until told to stop."""

    def __init__(self, producer: AIOKafkaProducer, topic: str, partitions: int):
        self.producer = producer
        self.topic = topic
        self.partitions = partitions
        self.sent: list[uuid.UUID] = []

    async def send(self) -> None:
        command_id = uuid.uuid4()
        envelope = ModelEventEnvelope[dict[str, object]](
            payload={"command_id": str(command_id), "work_seconds": WORK_SECONDS},
            correlation_id=command_id,
            event_type=derive_event_type_alias_for_topic(self.topic),
        )
        await self.producer.send_and_wait(
            self.topic,
            envelope.model_dump_json().encode(),
            partition=len(self.sent) % self.partitions,
        )
        self.sent.append(command_id)

    async def run(self) -> None:
        while True:
            await self.send()
            await asyncio.sleep(PUBLISH_EVERY_SECONDS)


def _rows(store: EphemeralPostgres) -> list[tuple[str, str, str]]:
    connection = store.connect()
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT command_id::text, worker, step FROM omn28296_runs ORDER BY seq"
            )
            return cursor.fetchall()
    finally:
        connection.close()


def _doubles(
    store: EphemeralPostgres,
    sent: list[uuid.UUID],
    partitions: int,
    stopped_at: float,
) -> list[str]:
    """Where each command run twice sat, who ran it and when against the stop."""
    connection = store.connect()
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT command_id::text, array_agg(worker ORDER BY seq), "
                "array_agg(at ORDER BY seq) FROM omn28296_runs "
                "WHERE step = 'start' GROUP BY command_id HAVING count(*) > 1 "
                "ORDER BY min(seq)"
            )
            rows = cursor.fetchall()
    finally:
        connection.close()
    index = {str(command_id): i for i, command_id in enumerate(sent)}
    return [
        f"p{index[c] % partitions}@{index[c] // partitions}:{'>'.join(workers)}:"
        + ",".join(f"{at - stopped_at:+.1f}s" for at in times)
        for c, workers, times in rows
    ]


def _refused_commits(log: Path) -> list[str]:
    found = re.findall(
        r"serial_commit_refused partition=(\d+) offset=(\d+)", log.read_text()
    )
    return [f"p{partition}@{offset}" for partition, offset in found]


def _in_flight(store: EphemeralPostgres, worker: str) -> set[str]:
    rows = _rows(store)
    started = {c for c, w, s in rows if w == worker and s == "start"}
    return started - {c for c, w, s in rows if w == worker and s == "finish"}


async def _drive(
    broker: str,
    store: EphemeralPostgres,
    tmp_path: Path,
    partitions: int,
) -> dict[str, object]:
    run = uuid.uuid4().hex[:8]
    prefix = "onex.evt.omnibase-infra.omn28296"  # onex-topic-allow: test fixture
    command_topic = f"{prefix}-effect-command-{run}.v1"
    done_topic = f"{prefix}-effect-done-{run}.v1"
    contract = tmp_path / "contract.yaml"
    contract.write_text(
        "name: node_omn28296_slow_effect\n"
        "node_type: EFFECT_GENERIC\n"
        "contract_version: 1.0.0\n"
        "description: OMN-28296 two effects runtimes fixture\n"
        "runtime_profiles: [effects]\n"
        f"event_bus:\n  subscribe_topics:\n    - {command_topic}\n"
        "published_events:\n"
        f"  - event_type: SlowDone\n    topic: {done_topic}\n",
        encoding="utf-8",
    )
    admin = AIOKafkaAdminClient(bootstrap_servers=broker)
    await admin.start()
    try:
        await admin.create_topics(
            [NewTopic(command_topic, partitions, 1), NewTopic(done_topic, 1, 1)]
        )
    finally:
        await admin.close()
    created = store.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-c",
        "CREATE TABLE omn28296_runs (seq bigserial, command_id uuid, "
        "worker text, step text, at double precision "
        "DEFAULT extract(epoch FROM clock_timestamp()))",
    )
    assert created.returncode == 0, created.stderr

    env = {
        **os.environ,
        "RUNTIME_PROFILE": "effects",
        "KAFKA_BOOTSTRAP_SERVERS": broker,
        "KAFKA_BROKER_ALLOWLIST": broker,
        "OMN28296_STORE_DSN": f"postgresql://postgres@127.0.0.1:{store.port}/postgres",
    }
    argv = [broker, str(contract), f"omn28296-{run}", command_topic]

    producer = AIOKafkaProducer(bootstrap_servers=broker)
    await producer.start()
    done = AIOKafkaConsumer(
        done_topic, bootstrap_servers=broker, auto_offset_reset="earliest"
    )
    await done.start()
    completions: list[str] = []

    async def _collect() -> None:
        async for record in done:
            envelope = ModelEventEnvelope[dict[str, str]].model_validate_json(
                record.value
            )
            completions.append(envelope.payload["command_id"])

    collector = asyncio.create_task(_collect())
    load = _Load(producer, command_topic, partitions)
    old = _Copy("old", argv, env, tmp_path)
    new: _Copy | None = None
    publisher: asyncio.Task[None] | None = None
    try:
        await _until(
            lambda: "ready" in old.lines and old.held() == partitions,
            "the old copy ready with every partition",
            old,
        )
        # One command per partition first, so every partition has a committed
        # offset before the group changes, as a long-lived lane's group does.
        for _ in range(partitions):
            await load.send()
        await _until(lambda: len(completions) >= partitions, "the warm-up", old)

        publisher = asyncio.create_task(load.run())
        await _until(lambda: bool(_in_flight(store, "old")), "work in flight", old)
        in_flight_at_join = len(_in_flight(store, "old"))
        new = _Copy("new", argv, env, tmp_path)
        joined_at = len(load.sent)
        await _until(lambda: "ready" in new.lines, "the new copy ready", new)
        ready_while_old_lives = old.process.poll() is None
        held_at_ready = (old.held(), new.held())
        sent_at_ready = len(load.sent)
        await asyncio.sleep(8.0)  # both copies members, load still arriving

        old_held_at_stop = old.held()
        if old_held_at_stop:
            await _until(lambda: bool(_in_flight(store, "old")), "work on old", old)
        cut = _in_flight(store, "old")
        stopped_at = time.time()
        os.kill(old.process.pid, signal.SIGTERM)
        old.process.wait(timeout=60)
        sent_at_exit = len(load.sent)
        await _until(
            lambda: new.held() == partitions, "the new copy holding all", new, 180
        )
        await asyncio.sleep(5.0)
        publisher.cancel()
        sent = {str(command_id) for command_id in load.sent}
        await _until(
            lambda: sent <= {c for c, _, s in _rows(store) if s == "finish"}
            and sent <= set(completions),
            "every command finished and answered",
            new,
            180,
        )
        await asyncio.sleep(10.0)  # a late redelivery would show here
        new_alive = new.process.poll() is None
    finally:
        if publisher is not None:
            publisher.cancel()
        collector.cancel()
        old.kill()
        if new is not None:
            new.kill()
        await producer.stop()
        await done.stop()

    rows = _rows(store)
    starts = Counter(c for c, _, s in rows if s == "start")
    finishes = Counter(c for c, _, s in rows if s == "finish")
    answers = Counter(completions)
    result = {
        "partitions": partitions,
        "published": len(sent),
        "published_after_join": len(sent) - joined_at,
        "published_before_ready": sent_at_ready,
        "published_after_old_exit": len(sent) - sent_at_exit,
        "ran_by_old": sum(1 for _, w, s in rows if w == "old" and s == "start"),
        "ran_by_new": sum(1 for _, w, s in rows if w == "new" and s == "start"),
        "in_flight_at_join": in_flight_at_join,
        "old_held_at_stop": old_held_at_stop,
        "in_flight_at_stop": len(cut),
        "lost": sorted(c for c in sent if not finishes[c] or not answers[c]),
        "started_twice": sorted(c for c in sent if starts[c] > 1),
        "finished_twice": sorted(c for c in sent if finishes[c] > 1),
        "answered_twice": sorted(c for c in sent if answers[c] > 1),
        "ready_while_old_lives": ready_while_old_lives,
        "held_at_ready_old_new": held_at_ready,
        "new_alive": new_alive,
        "old_exit": old.process.returncode,
        "doubled_from_stop": _doubles(store, load.sent, partitions, stopped_at),
        "old_commit_refused": _refused_commits(old.log),
    }
    print(
        "OMN-28296 counts "
        + " ".join(
            f"{key}={len(value) if isinstance(value, list) else value}"
            for key, value in result.items()
        )
    )
    for key in ("doubled_from_stop", "old_commit_refused"):
        print(f"OMN-28296 {key} {result[key]}")
    return result


@pytest.mark.parametrize("partitions", [1, 6])
def test_second_effects_runtime_loses_and_doubles_nothing(
    broker: str, store: EphemeralPostgres, tmp_path: Path, partitions: int
) -> None:
    result = asyncio.run(_drive(broker, store, tmp_path, partitions))
    assert result["ready_while_old_lives"] and result["new_alive"], result
    assert result["old_exit"] == 0, result
    assert result["in_flight_at_join"], result
    assert result["in_flight_at_stop"] or not result["old_held_at_stop"], result
    assert result["ran_by_new"], result
    assert result["lost"] == [], result
    assert result["started_twice"] == [], result
    assert result["finished_twice"] == [], result
    assert result["answered_twice"] == [], result
