# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A topic a peer of the group holds is served; anything else is a loss (OMN-28296).

The broker-free half of the proof. The coordinator's answer is supplied through
the admin client; the two-runtime scenario on a real broker is
``tests/integration/event_bus/test_two_runtimes_share_groups_redpanda_omn28296.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiokafka.coordinator.protocol import ConsumerProtocolMemberAssignment
from aiokafka.errors import KafkaError

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models import ModelEventBusReadiness
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.handlers import kafka_group_peer
from omnibase_infra.handlers.event_bus_recovering import EventBusRecovering
from omnibase_infra.models.model_event_bus_recovery_config import (
    ModelEventBusRecoveryConfig,
)

pytestmark = pytest.mark.unit

TOPIC = "test-required-topic"
GROUP = "omn28296-group"
SELF = "self-member"


def _row(member_id: str, *, holds: bool) -> tuple[object, ...]:
    assignment = ConsumerProtocolMemberAssignment(
        0, [(TOPIC, [0])] if holds else [], b""
    ).encode()
    return (member_id, "client", "host", b"", assignment)


def _described(*rows: tuple[object, ...]) -> list[SimpleNamespace]:
    return [SimpleNamespace(groups=[(0, GROUP, "Stable", "consumer", "range", rows)])]


def _bus(
    monkeypatch: pytest.MonkeyPatch, *, alive: bool = True
) -> tuple[EventBusRecovering, AsyncMock, list[float], MagicMock]:
    local = EventBusInmemory(max_history=10)
    now = [1000.0]
    exit_process = MagicMock()
    bus = EventBusRecovering(
        config=ModelKafkaEventBusConfig(bootstrap_servers="localhost:9092"),
        recovery=ModelEventBusRecoveryConfig.from_contract(),
        local_bus=local,
        local_start=local.start,
        local_close=local.close,
        local_health_check=local.health_check,
        alarm_topic="runtime-bus",
        consumer_group="test-runtime",
        clock=lambda: now[0],
        exit_process=exit_process,
    )

    async def read(self: EventBusKafka) -> ModelEventBusReadiness:
        return ModelEventBusReadiness(
            is_ready=False,
            consumers_started=True,
            assignments={TOPIC: []},
            consume_tasks_alive={TOPIC: alive},
            required_topics=(TOPIC,),
            required_topics_ready=False,
        )

    monkeypatch.setattr(EventBusKafka, "get_readiness_status", read)
    consumer = SimpleNamespace(
        _group_id=GROUP, _coordinator=SimpleNamespace(member_id=SELF)
    )
    monkeypatch.setitem(bus._group_consumers, (TOPIC, GROUP), consumer)
    admin = AsyncMock()
    bus._standby_check._admin = admin
    return bus, admin, now, exit_process


async def _run_past_every_try(bus: EventBusRecovering, now: list[float]) -> None:
    recovery = ModelEventBusRecoveryConfig.from_contract()
    await bus._check_assignments()
    for _ in range(recovery.empty_assignment_max_resubscribes + 1):
        now[0] += recovery.empty_assignment_window_seconds
        await bus._check_assignments()


async def test_a_peer_holder_makes_the_standby_ready_and_keeps_it_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bus, admin, now, exit_process = _bus(monkeypatch)
    admin.describe_consumer_groups.return_value = _described(
        _row(SELF, holds=False), _row("peer", holds=True)
    )
    resubscribe = AsyncMock()
    monkeypatch.setattr(bus, "_enter_fallback", resubscribe)

    status = await bus.get_readiness_status()
    await _run_past_every_try(bus, now)

    assert status.is_ready
    assert status.peer_served_topics == (TOPIC,)
    assert status.assignments == {TOPIC: []}
    resubscribe.assert_not_awaited()
    exit_process.assert_not_called()


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param((), id="empty-group"),
        pytest.param((_row(SELF, holds=True),), id="only-this-member"),
        pytest.param((_row("peer", holds=True),), id="fenced-off"),
        pytest.param(
            (_row(SELF, holds=False), _row("peer", holds=False)), id="no-holder"
        ),
    ],
)
async def test_without_another_holder_the_declared_restart_happens(
    monkeypatch: pytest.MonkeyPatch, rows: tuple[tuple[object, ...], ...]
) -> None:
    bus, admin, now, exit_process = _bus(monkeypatch)
    admin.describe_consumer_groups.return_value = _described(*rows)
    monkeypatch.setattr(bus, "_enter_fallback", AsyncMock())

    assert not (await bus.get_readiness_status()).is_ready
    await _run_past_every_try(bus, now)

    exit_process.assert_called_once_with(1)


async def test_a_failed_probe_is_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    bus, admin, _now, _exit = _bus(monkeypatch)
    admin.describe_consumer_groups.side_effect = KafkaError("no answer")

    assert not (await bus.get_readiness_status()).is_ready
    admin.close.assert_awaited_once()


async def test_an_ended_consume_loop_is_not_asked_about(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bus, admin, _now, _exit = _bus(monkeypatch, alive=False)

    assert not (await bus.get_readiness_status()).is_ready
    admin.describe_consumer_groups.assert_not_awaited()


async def test_the_gateway_pull_consumer_asks_the_same_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin = AsyncMock()
    admin.describe_consumer_groups.return_value = _described(
        _row(SELF, holds=False), _row("peer", holds=True)
    )
    monkeypatch.setattr(
        kafka_group_peer, "AIOKafkaAdminClient", MagicMock(return_value=admin)
    )
    source = SimpleNamespace(
        _consumer=SimpleNamespace(_coordinator=SimpleNamespace(member_id=SELF)),
        _group=GROUP,
        _config=ModelKafkaEventBusConfig(bootstrap_servers="localhost:9092"),
        _physical_topics=(TOPIC,),
        _refused_physical_topics=set(),
    )

    assert await kafka_group_peer.pull_consumer_served_by_peer(source)
    assert not await kafka_group_peer.pull_consumer_served_by_peer(object())
