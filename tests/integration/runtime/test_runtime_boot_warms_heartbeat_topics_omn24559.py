# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Integration: RuntimeHostProcess.start() warms producer metadata before introspection (OMN-24559).

Runs the real ``RuntimeHostProcess.start()`` against a Kafka-shaped bus and asserts the
bus starts, the three runtime topics resolve, and only then the introspection step runs.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.models.runtime import ModelRuntimeIntrospectionConfig
from omnibase_infra.runtime.runtime_host_process import RuntimeHostProcess
from omnibase_infra.services.service_node_introspection import ServiceNodeIntrospection
from tests.helpers.runtime_helpers import (
    injected_host_parts,
    make_runtime_config,
    seed_mock_handlers,
)

pytestmark = pytest.mark.integration

CONTRACTS_DIR = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "omnibase_infra"
    / "nodes"
    / "node_registration_orchestrator"
)


class _KafkaLikeBus(EventBusInmemory):
    """An in-memory bus that carries a Kafka-style producer and bus binding."""

    def __init__(self, partitions_for: AsyncMock, order: list[str]) -> None:
        super().__init__()
        self._producer: Any = SimpleNamespace(partitions_for=partitions_for)
        self._order = order

    def resolve_bus_binding(self, topic: str) -> SimpleNamespace:
        return SimpleNamespace(physical_topic=f"physical.{topic}")

    async def start(self) -> None:
        self._order.append("bus-start")
        await super().start()


def _service(bus: EventBusInmemory) -> ServiceNodeIntrospection:
    return ServiceNodeIntrospection.from_contract_dir(
        contracts_dir=CONTRACTS_DIR,
        event_bus=bus,
        node_name="boot-bus-test",
        environment="local",
    )


@pytest.mark.asyncio
async def test_runtime_start_warms_before_the_introspection_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    async def _partitions(topic: str) -> set[int]:
        order.append("warm")
        return {0}

    bus = _KafkaLikeBus(AsyncMock(side_effect=_partitions), order)
    process = RuntimeHostProcess(
        **injected_host_parts(),
        event_bus=bus,
        config=make_runtime_config(),
        introspection_service=_service(bus),
        introspection_config=ModelRuntimeIntrospectionConfig(
            enabled=True, jitter_max_ms=0, throttle_min_interval_s=10
        ),
        heartbeat_required=True,
    )
    seed_mock_handlers(process)
    real_publish = process._publish_introspection_with_jitter

    async def _recording_publish(correlation_id: Any) -> None:
        order.append("introspection")
        await real_publish(correlation_id)

    monkeypatch.setattr(
        process, "_publish_introspection_with_jitter", _recording_publish
    )
    try:
        await process.start()
    finally:
        await process.stop()
        await bus.close()

    assert order[:5] == ["bus-start", "warm", "warm", "warm", "introspection"]
