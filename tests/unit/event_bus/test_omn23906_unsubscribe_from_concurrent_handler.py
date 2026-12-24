# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-23906: a handler on a concurrent subscription can end its reply read.

The harness delegation waiter runs inside the delegate-skill command handler,
whose subscription declares ``consume_concurrency``. It subscribes a per-request
reply group, takes its reply and calls ``await unsubscribe()``. ``drain`` waited
for every record task on the whole bus, which includes the task running that
very handler: the handler waited on itself until the dispatch deadline, the
caller got no terminal, and the paused reply consumer stayed a group member.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from aiokafka import AIOKafkaConsumer
from aiokafka.structs import TopicPartition

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig

pytestmark = pytest.mark.unit

COMMAND_TOPIC = "omn23906-command"
REPLY_TOPIC = "omn23906-reply"
COMMAND_GROUP = "test.omnimarket.omn23906.command.consume.v1"
REPLY_GROUP = "test-reply-harness-0f1e2d"

#: Far below the 600 s drain bound: a self-wait cannot finish inside it.
RETURN_WITHIN_SECONDS = 3.0


class _FakeConsumer:
    """One partition: serves fed records, records commits and ``stop``."""

    def __init__(self, topic: str) -> None:
        self._topic = topic
        self._messages: list[Any] = []
        self.commits: list[int] = []
        self.paused = False
        self.stopped = False

    def feed(self, offset: int) -> None:
        msg = MagicMock()
        msg.topic = self._topic
        msg.partition = 0
        msg.offset = offset
        msg.key = f"{self._topic}-{offset}".encode()
        msg.value = b'{"payload": "ok"}'
        msg.headers = ()
        self._messages.append(msg)

    async def getmany(self, *_: Any, **__: Any) -> dict[TopicPartition, list[Any]]:
        if not self._messages or self.paused:
            await asyncio.sleep(0.01)
            return {}
        batch, self._messages = self._messages, []
        return {TopicPartition(self._topic, 0): batch}

    def assignment(self) -> set[TopicPartition]:
        return {TopicPartition(self._topic, 0)}

    def pause(self, *_: TopicPartition) -> None:
        self.paused = True

    def seek(self, *_: Any) -> None:
        return None

    async def commit(self, offsets: dict[TopicPartition, Any]) -> None:
        self.commits.extend(int(value) for value in offsets.values())

    async def stop(self) -> None:
        self.stopped = True


def _producer() -> AsyncMock:
    producer = AsyncMock()
    producer._closed = False

    async def _send(topic: str, **_: Any) -> asyncio.Future[Any]:
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        future.set_result(SimpleNamespace(topic=topic, partition=0, offset=1))
        return future

    producer.send = AsyncMock(side_effect=_send)
    return producer


def _config() -> ModelKafkaEventBusConfig:
    return ModelKafkaEventBusConfig(
        bootstrap_servers="localhost:9092",
        environment="dev",
        dead_letter_topic="dlq-events",
    )


def _consumer_starter(
    bus: EventBusKafka, consumers: dict[str, _FakeConsumer]
) -> Callable[..., Awaitable[None]]:
    """Stand in for the broker join: install the fake consumer and its loop."""

    async def _start(topic: str, group_id: str, **_: Any) -> None:
        key = (topic, group_id)
        bus._pending_consumer_keys.discard(key)
        bus._group_consumers[key] = cast("AIOKafkaConsumer", consumers[topic])
        bus._group_consumer_tasks[key] = asyncio.create_task(
            bus._consume_loop(topic, group_id, uuid4())
        )
        bus._refresh_topic_consumer_views(topic)

    return _start


@pytest.mark.asyncio
@pytest.mark.parametrize("reply_arrives", [True, False], ids=["reply", "no-reply"])
async def test_concurrent_handler_ends_its_reply_read_and_the_member_leaves(
    reply_arrives: bool,
) -> None:
    consumers = {
        COMMAND_TOPIC: _FakeConsumer(COMMAND_TOPIC),
        REPLY_TOPIC: _FakeConsumer(REPLY_TOPIC),
    }
    outcomes: list[str] = []
    finished = asyncio.Event()

    with patch(
        "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
        return_value=_producer(),
    ):
        bus = EventBusKafka(config=_config())
        await bus.start()

        async def _on_command(_message: ModelEventMessage) -> None:
            queue: asyncio.Queue[ModelEventMessage] = asyncio.Queue()
            unsubscribe = await bus.subscribe(
                REPLY_TOPIC, group_id=REPLY_GROUP, on_message=queue.put
            )
            if reply_arrives:
                consumers[REPLY_TOPIC].feed(7)
            try:
                await asyncio.wait_for(queue.get(), timeout=0.5)
                outcome = "completed"
            except TimeoutError:
                outcome = "timeout"
            finally:
                await unsubscribe()
            outcomes.append(outcome)
            finished.set()

        bus.declare_consume_concurrency(
            topic=COMMAND_TOPIC, group_id=COMMAND_GROUP, max_in_flight_records=4
        )
        with patch.object(
            bus,
            "_start_consumer_for_topic_unlocked",
            _consumer_starter(bus, consumers),
        ):
            await bus.subscribe(
                COMMAND_TOPIC, group_id=COMMAND_GROUP, on_message=_on_command
            )
            consumers[COMMAND_TOPIC].feed(1)
            try:
                await asyncio.wait_for(finished.wait(), RETURN_WITHIN_SECONDS)
                members_after = set(bus._group_consumers)
            finally:
                # Without the fix the handler still waits on itself: cancel the
                # dispatch so close() does not sit out its drain window.
                for dispatch in list(bus._live_dispatches):
                    dispatch.cancel()
                await bus.close()

    assert outcomes == ["completed" if reply_arrives else "timeout"]
    assert consumers[REPLY_TOPIC].stopped, "the reply group kept its member"
    assert (REPLY_TOPIC, REPLY_GROUP) not in members_after


@pytest.mark.asyncio
async def test_drain_still_waits_for_the_subscriptions_own_concurrent_records() -> None:
    consumers = {COMMAND_TOPIC: _FakeConsumer(COMMAND_TOPIC)}
    started = asyncio.Event()
    release = asyncio.Event()

    async def _on_command(_message: ModelEventMessage) -> None:
        started.set()
        await release.wait()

    with patch(
        "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
        return_value=_producer(),
    ):
        bus = EventBusKafka(config=_config())
        await bus.start()
        bus.declare_consume_concurrency(
            topic=COMMAND_TOPIC, group_id=COMMAND_GROUP, max_in_flight_records=4
        )
        with patch.object(
            bus,
            "_start_consumer_for_topic_unlocked",
            _consumer_starter(bus, consumers),
        ):
            handle = await bus.subscribe(
                COMMAND_TOPIC, group_id=COMMAND_GROUP, on_message=_on_command
            )
            consumers[COMMAND_TOPIC].feed(1)
            await asyncio.wait_for(started.wait(), RETURN_WITHIN_SECONDS)

            drain = asyncio.create_task(handle.drain())
            await asyncio.sleep(0.2)
            assert not drain.done(), "drain did not wait for its own record"

            release.set()
            await asyncio.wait_for(drain, RETURN_WITHIN_SECONDS)
            assert consumers[COMMAND_TOPIC].commits == [2], (
                "drain returned before the record was committed"
            )
            await handle.stop()
            await bus.close()
