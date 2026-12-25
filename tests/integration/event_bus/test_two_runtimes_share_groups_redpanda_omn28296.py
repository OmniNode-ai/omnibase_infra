# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A runtime started beside the one it replaces is a ready standby (OMN-28296).

Two real ``EventBusRecovering`` buses join the same consumer groups of
one-partition readiness topics on a real broker. Bus one holds them. Bus two
holds nothing, which is what Kafka intends, and must read ready, keep its
subscriptions and not end its process. A real loss stays a loss: no other
holder, an unanswered probe or a fenced-off member with an ended consume loop
reads not ready and the declared restart still happens.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncGenerator, Callable, Coroutine
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiokafka.admin import AIOKafkaAdminClient

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.kafka_transport import KafkaTransport
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.handlers.event_bus_recovering import EventBusRecovering
from omnibase_infra.handlers.kafka_group_peer import pull_consumer_served_by_peer
from omnibase_infra.models.model_event_bus_recovery_config import (
    ModelEventBusRecoveryConfig,
)
from tests.helpers.service_env import require_service_env

from .conftest import BUS_TEST_ENVIRONMENT

pytestmark = [pytest.mark.integration, pytest.mark.kafka]

_HOSTNAME = "omnibase_infra.event_bus.event_bus_kafka.socket.gethostname"


@pytest.fixture(autouse=True, scope="module")
def _require_kafka() -> None:
    require_service_env(
        opt_in="KAFKA_INTEGRATION_TESTS",
        endpoint="KAFKA_BOOTSTRAP_SERVERS",
        workflow=".github/workflows/ci.yml (service-integration-suites)",
        service="Kafka/Redpanda",
    )


@pytest.fixture
async def topics(
    ensure_test_topic: Callable[[str, int], Coroutine[None, None, str]],
) -> tuple[str, ...]:
    suffix = uuid.uuid4().hex[:10]
    return tuple(
        [
            await ensure_test_topic(f"onex.evt.platform.omn28296-{n}-{suffix}.v1", 1)
            for n in ("registered", "deregistered", "heartbeat")
        ]
    )


class _Runtime:
    """One runtime bus with an injected clock and process exit."""

    def __init__(self, probe_timeout_seconds: float) -> None:
        self.recovery = ModelEventBusRecoveryConfig.from_contract()
        self.now = 1000.0
        self.exit_process = MagicMock()
        local = EventBusInmemory(max_history=10)
        self.bus = EventBusRecovering(
            config=ModelKafkaEventBusConfig(
                bootstrap_servers=os.environ["KAFKA_BOOTSTRAP_SERVERS"],
                environment=BUS_TEST_ENVIRONMENT,
                timeout_seconds=30,
                session_timeout_ms=6000,
                heartbeat_interval_ms=1000,
                consumer_stall_probe_timeout_seconds=probe_timeout_seconds,
            ),
            recovery=self.recovery,
            local_bus=local,
            local_start=local.start,
            local_close=local.close,
            local_health_check=local.health_check,
            alarm_topic="runtime-bus",
            consumer_group="omn28296-runtime",
            clock=lambda: self.now,
            exit_process=self.exit_process,
        )

    async def join(self, host: str, group: str, topics: tuple[str, ...]) -> None:
        async def on_message(_message: Any) -> None:
            return None

        with patch(_HOSTNAME, return_value=host):
            await self.bus.start()
            for topic in topics:
                await self.bus.subscribe(
                    topic,
                    group_id=group,
                    on_message=on_message,
                    required_for_readiness=True,
                )

    def held(self) -> int:
        return sum(
            bool(consumer.assignment())
            for consumer in self.bus._group_consumers.values()
        )

    async def run_supervisor_past_every_try(self) -> None:
        await self.bus._check_assignments()
        for _ in range(self.recovery.empty_assignment_max_resubscribes + 2):
            self.now += self.recovery.empty_assignment_window_seconds
            await self.bus._check_assignments()


@pytest.fixture
async def runtimes() -> AsyncGenerator[Callable[..., _Runtime], None]:
    made: list[_Runtime] = []

    def make(probe_timeout_seconds: float = 10.0) -> _Runtime:
        made.append(_Runtime(probe_timeout_seconds))
        return made[-1]

    yield make
    patch.stopall()
    for runtime in made:
        await runtime.bus.close()


async def _until(predicate: Callable[[], bool], seconds: float = 60.0) -> None:
    async with asyncio.timeout(seconds):
        while not predicate():
            await asyncio.sleep(0.2)


async def _ready_within(runtime: _Runtime, seconds: float = 60.0) -> None:
    async with asyncio.timeout(seconds):
        while not (await runtime.bus.get_readiness_status()).is_ready:
            await asyncio.sleep(0.2)


async def _standby_takes_over(
    one: _Runtime, two: _Runtime, topics: tuple[str, ...]
) -> None:
    """The holder reads ready, the standby survives, then inherits everything."""
    await _ready_within(two)
    assert one.held() == len(topics)
    assert two.held() == 0
    spy = AsyncMock(wraps=two.bus._enter_fallback)
    with patch.object(two.bus, "_enter_fallback", spy):
        await two.run_supervisor_past_every_try()
        status = await two.bus.get_readiness_status()
    assert status.is_ready, status
    assert sorted(status.peer_served_topics) == sorted(topics)
    assert not any(status.assignments.get(topic) for topic in topics)
    spy.assert_not_awaited()
    two.exit_process.assert_not_called()
    holder = await one.bus.get_readiness_status()
    assert holder.is_ready
    assert holder.peer_served_topics == ()

    await one.bus.close()
    await _until(lambda: two.held() == len(topics))
    after = await two.bus.get_readiness_status()
    assert after.is_ready
    assert after.peer_served_topics == ()


@pytest.mark.asyncio
async def test_standby_is_ready_while_the_old_runtime_holds_the_topics(
    runtimes: Callable[..., _Runtime], topics: tuple[str, ...]
) -> None:
    group = f"omn28296-{uuid.uuid4().hex[:8]}"
    one, two = runtimes(), runtimes()
    await one.join("runtime-a-old", group, topics)
    await _until(lambda: one.held() == len(topics))
    await two.join("runtime-b-new", group, topics)

    await _standby_takes_over(one, two, topics)


@pytest.mark.asyncio
async def test_long_group_name_hashes_the_member_id(
    runtimes: Callable[..., _Runtime], topics: tuple[str, ...]
) -> None:
    """A hash, not the host name, then orders the two members.

    Either bus may hold any topic, so both are asserted alike.
    """
    group = f"omn28296-{uuid.uuid4().hex[:8]}-{'g' * 225}"
    one, two = runtimes(), runtimes()
    await one.join("runtime-a-old", group, topics)
    await _until(lambda: one.held() == len(topics))
    await two.join("runtime-b-new", group, topics)
    ids = [
        [c._group_instance_id for c in r.bus._group_consumers.values()]
        for r in (one, two)
    ]
    assert not set(ids[0]) & set(ids[1])
    assert not any("runtime-" in member for member in ids[0] + ids[1])
    await asyncio.sleep(3.0)  # let the rebalance the second join opened settle
    await _until(lambda: one.held() + two.held() == len(topics))

    for runtime in (one, two):
        await _ready_within(runtime)
        with patch.object(runtime.bus, "_enter_fallback", AsyncMock()) as again:
            await runtime.run_supervisor_past_every_try()
        again.assert_not_awaited()
        runtime.exit_process.assert_not_called()

    await one.bus.close()
    await _until(lambda: two.held() == len(topics))
    assert (await two.bus.get_readiness_status()).is_ready


@pytest.mark.asyncio
async def test_fenced_member_with_an_ended_loop_is_not_ready(
    runtimes: Callable[..., _Runtime], topics: tuple[str, ...]
) -> None:
    """One host name is one static member id: the second fences the first off."""
    group = f"omn28296-{uuid.uuid4().hex[:8]}"
    one, two = runtimes(), runtimes()
    await one.join("runtime-same", group, topics)
    await _until(lambda: one.held() == len(topics))
    await two.join("runtime-same", group, topics)
    await _ready_within(two)
    for task in list(one.bus._group_consumer_tasks.values()):
        task.cancel()
    await asyncio.sleep(0)
    for consumer in one.bus._group_consumers.values():
        patch.object(consumer, "assignment", return_value=set()).start()

    status = await one.bus.get_readiness_status()

    assert not status.is_ready, status
    assert status.peer_served_topics == ()


@pytest.mark.asyncio
async def test_no_other_holder_is_a_loss_and_the_process_exits(
    runtimes: Callable[..., _Runtime], topics: tuple[str, ...]
) -> None:
    """The old member has gone: the coordinator names only this consumer."""
    group = f"omn28296-{uuid.uuid4().hex[:8]}"
    one, two = runtimes(), runtimes()
    await one.join("runtime-a-old", group, topics)
    await _until(lambda: one.held() == len(topics))
    await two.join("runtime-b-new", group, topics)
    await one.bus.close()
    await _until(lambda: two.held() == len(topics))
    for consumer in two.bus._group_consumers.values():
        patch.object(consumer, "assignment", return_value=set()).start()

    assert not (await two.bus.get_readiness_status()).is_ready
    with patch.object(two.bus, "_enter_fallback", AsyncMock()) as resubscribe:
        await two.run_supervisor_past_every_try()

    assert resubscribe.await_count == two.recovery.empty_assignment_max_resubscribes
    two.exit_process.assert_called_with(1)


@pytest.mark.asyncio
async def test_unanswered_probe_is_a_loss_and_the_process_exits(
    runtimes: Callable[..., _Runtime], topics: tuple[str, ...]
) -> None:
    group = f"omn28296-{uuid.uuid4().hex[:8]}"
    one, two = runtimes(), runtimes(probe_timeout_seconds=1.0)
    await one.join("runtime-a-old", group, topics)
    await _until(lambda: one.held() == len(topics))
    await two.join("runtime-b-new", group, topics)
    await _ready_within(two)

    async def never(*_args: object, **_kwargs: object) -> None:
        await asyncio.Event().wait()

    with (
        patch.object(AIOKafkaAdminClient, "describe_consumer_groups", never),
        patch.object(two.bus, "_enter_fallback", AsyncMock()) as resubscribe,
    ):
        assert not (await two.bus.get_readiness_status()).is_ready
        await two.run_supervisor_past_every_try()

    assert resubscribe.await_count == two.recovery.empty_assignment_max_resubscribes
    two.exit_process.assert_called_with(1)


@pytest.mark.asyncio
async def test_pull_consumer_standby_is_not_membership_lost(
    runtimes: Callable[..., _Runtime], topics: tuple[str, ...]
) -> None:
    """The gateway's pull consumer asks the same peer check before it rejoins."""
    config = runtimes().bus.config
    group = f"omn28296-{uuid.uuid4().hex[:8]}"
    pair = [
        KafkaTransport(config=config, group=group, topics=topics[:1]) for _ in range(2)
    ]
    try:
        for transport in pair:
            await transport.start()
        async with asyncio.timeout(60):
            while sorted(t.has_group_membership() for t in pair) != [False, True]:
                for transport in pair:
                    await transport.poll(max_messages=1, timeout_ms=200)
        standby, holder = sorted(pair, key=KafkaTransport.has_group_membership)

        assert await pull_consumer_served_by_peer(standby)
        assert not await pull_consumer_served_by_peer(holder)
    finally:
        for transport in pair:
            await transport.close()
