# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The shipped recovery contract drives the assignment supervisor end to end.

Loads the real ``contracts/runtime_event_bus_recovery.yaml`` through
``ModelEventBusRecoveryConfig.from_contract`` and runs the real
``EventBusRecovering`` supervisor loop over an in-memory local bus: a started
bus whose required topic stays unassigned re-subscribes once per declared
window and then exits the process with code 1 (OMN-27397).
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

TOPIC = "integration-required-topic"


async def test_unassigned_bus_resubscribes_then_exits_per_shipped_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recovery = ModelEventBusRecoveryConfig.from_contract()
    local_bus = EventBusInmemory(max_history=10)
    now = [1000.0]
    exit_process = MagicMock()
    bus = EventBusRecovering(
        config=ModelKafkaEventBusConfig(bootstrap_servers="localhost:9092"),
        recovery=recovery,
        local_bus=local_bus,
        local_start=local_bus.start,
        local_close=local_bus.close,
        local_health_check=local_bus.health_check,
        alarm_topic="runtime-bus",
        consumer_group="integration-runtime",
        clock=lambda: now[0],
        exit_process=exit_process,
    )
    resubscribe = AsyncMock()
    monkeypatch.setattr(bus, "_enter_fallback", resubscribe)

    unassigned = ModelEventBusReadiness(
        is_ready=False,
        consumers_started=True,
        assignments={},
        consume_tasks_alive={TOPIC: False},
        required_topics=(TOPIC,),
        required_topics_ready=False,
    )

    async def read(self: EventBusKafka) -> ModelEventBusReadiness:
        return unassigned

    monkeypatch.setattr(EventBusKafka, "get_readiness_status", read)

    await bus._check_assignments()
    for _ in range(recovery.empty_assignment_max_resubscribes):
        now[0] += recovery.empty_assignment_window_seconds
        await bus._check_assignments()
    assert resubscribe.await_count == recovery.empty_assignment_max_resubscribes
    exit_process.assert_not_called()

    now[0] += recovery.empty_assignment_window_seconds
    await bus._check_assignments()
    exit_process.assert_called_once_with(1)
