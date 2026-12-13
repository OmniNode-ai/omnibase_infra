# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A started runtime bus whose required topics stay unassigned heals itself.

The dev runtime lost every bus subscription on 2026-12-13 and stayed not ready
(event_bus assignments empty) until a container restart. The assignment
supervisor re-subscribes after the contract-declared window and exits non-zero
after the declared number of tries, so the restart policy heals the rest.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models import ModelEventBusReadiness
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.handlers.event_bus_recovering import EventBusRecovering
from omnibase_infra.models.model_event_bus_recovery_config import (
    ModelEventBusRecoveryConfig,
)

pytestmark = pytest.mark.unit

TOPIC = "test-required-topic"


def _readiness(*, started: bool, assigned: bool) -> ModelEventBusReadiness:
    return ModelEventBusReadiness(
        is_ready=started and assigned,
        consumers_started=started,
        assignments={TOPIC: [0]} if assigned else {},
        consume_tasks_alive={TOPIC: assigned},
        required_topics=(TOPIC,),
        required_topics_ready=started and assigned,
    )


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _make_bus(
    monkeypatch: pytest.MonkeyPatch,
    readiness: list[ModelEventBusReadiness],
) -> tuple[
    EventBusRecovering, _Clock, AsyncMock, MagicMock, ModelEventBusRecoveryConfig
]:
    recovery = ModelEventBusRecoveryConfig.from_contract()
    local_bus = EventBusInmemory(max_history=10)
    clock = _Clock()
    exit_process = MagicMock()
    bus = EventBusRecovering(
        config=ModelKafkaEventBusConfig(bootstrap_servers="localhost:9092"),
        recovery=recovery,
        local_bus=local_bus,
        local_start=local_bus.start,
        local_close=local_bus.close,
        local_health_check=local_bus.health_check,
        alarm_topic="runtime-bus",
        consumer_group="test-runtime",
        clock=clock,
        exit_process=exit_process,
    )
    resubscribe = AsyncMock()
    monkeypatch.setattr(bus, "_enter_fallback", resubscribe)

    async def read(self: EventBusKafka) -> ModelEventBusReadiness:
        return readiness[0]

    monkeypatch.setattr(EventBusKafka, "get_readiness_status", read)
    return bus, clock, resubscribe, exit_process, recovery


def test_contract_declares_the_supervisor_window() -> None:
    recovery = ModelEventBusRecoveryConfig.from_contract()
    assert recovery.empty_assignment_window_seconds > 0
    assert recovery.empty_assignment_max_resubscribes >= 1


async def test_empty_assignments_inside_the_window_do_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readiness = [_readiness(started=True, assigned=False)]
    bus, clock, resubscribe, exit_process, recovery = _make_bus(monkeypatch, readiness)
    await bus._check_assignments()
    clock.now += recovery.empty_assignment_window_seconds - 1
    await bus._check_assignments()
    resubscribe.assert_not_awaited()
    exit_process.assert_not_called()


async def test_empty_assignments_past_the_window_resubscribe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readiness = [_readiness(started=True, assigned=False)]
    bus, clock, resubscribe, exit_process, recovery = _make_bus(monkeypatch, readiness)
    await bus._check_assignments()
    clock.now += recovery.empty_assignment_window_seconds
    await bus._check_assignments()
    assert resubscribe.await_count == 1
    exit_process.assert_not_called()


async def test_a_ready_bus_resets_the_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readiness = [_readiness(started=True, assigned=False)]
    bus, clock, resubscribe, _exit_process, recovery = _make_bus(monkeypatch, readiness)
    await bus._check_assignments()
    readiness[0] = _readiness(started=True, assigned=True)
    clock.now += recovery.empty_assignment_window_seconds
    await bus._check_assignments()
    readiness[0] = _readiness(started=True, assigned=False)
    await bus._check_assignments()
    clock.now += recovery.empty_assignment_window_seconds - 1
    await bus._check_assignments()
    resubscribe.assert_not_awaited()


async def test_a_bus_that_has_not_started_is_not_supervised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readiness = [_readiness(started=False, assigned=False)]
    bus, clock, resubscribe, exit_process, recovery = _make_bus(monkeypatch, readiness)
    await bus._check_assignments()
    clock.now += recovery.empty_assignment_window_seconds * 10
    await bus._check_assignments()
    resubscribe.assert_not_awaited()
    exit_process.assert_not_called()


async def test_exits_non_zero_after_the_declared_tries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readiness = [_readiness(started=True, assigned=False)]
    bus, clock, resubscribe, exit_process, recovery = _make_bus(monkeypatch, readiness)
    await bus._check_assignments()
    for _ in range(recovery.empty_assignment_max_resubscribes):
        clock.now += recovery.empty_assignment_window_seconds
        await bus._check_assignments()
    assert resubscribe.await_count == recovery.empty_assignment_max_resubscribes
    exit_process.assert_not_called()
    clock.now += recovery.empty_assignment_window_seconds
    await bus._check_assignments()
    exit_process.assert_called_once_with(1)
    assert resubscribe.await_count == recovery.empty_assignment_max_resubscribes
