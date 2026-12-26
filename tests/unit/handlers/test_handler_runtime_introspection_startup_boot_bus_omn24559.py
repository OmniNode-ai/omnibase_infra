# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The startup handler warms the producer's topic metadata as it boots the bus (OMN-24559).

Recorded 2026-12-12 on the dev runtime: the startup introspection published at
06:07:30 on a topic the producer already knew, but the first heartbeat (and the
confirming heartbeat beside it) built its body at 06:07:30 and reached the broker
at 06:08:00.877 -- 30 s later, both released together -- because the producer's
first send to a topic it had never used waited on a metadata round trip while the
runtime's consumers were still joining their groups. ``/ready`` read 503 with the
``heartbeat`` row false ("no heartbeat published yet") for that whole wait; a longer
wait is the 20 failed probes the idle-restore loop recreated the runtime on.

``boot`` starts the bus and resolves the partitions of the topics the runtime
publishes on before any consumer joins, so the first send finds them known.

Exemplar: tests/unit/runtime/test_runtime_host_process_heartbeat_required.py.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.handlers import handler_runtime_introspection_startup as handler_mod
from omnibase_infra.handlers.handler_runtime_introspection_startup import (
    HandlerRuntimeIntrospectionStartup,
)
from omnibase_infra.models.runtime import ModelRuntimeIntrospectionConfig
from omnibase_infra.models.runtime_timeouts import RUNTIME_TIMEOUTS
from omnibase_infra.runtime.runtime_host_process import RuntimeHostProcess
from omnibase_infra.services.service_node_introspection import ServiceNodeIntrospection
from tests.helpers.runtime_helpers import (
    injected_host_parts,
    make_runtime_config,
    seed_mock_handlers,
)

pytestmark = pytest.mark.unit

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
async def test_boot_resolves_the_heartbeat_topic_after_the_bus_starts() -> None:
    order: list[str] = []

    async def _partitions(topic: str) -> set[int]:
        order.append(topic)
        return {0}

    bus = _KafkaLikeBus(AsyncMock(side_effect=_partitions), order)
    service = _service(bus)

    warmed = await HandlerRuntimeIntrospectionStartup().boot(bus, service)
    await bus.close()

    assert warmed == 3
    assert order[0] == "bus-start"
    assert f"physical.{service._heartbeat_topic}" in order


@pytest.mark.asyncio
async def test_boot_survives_a_failing_and_a_slow_broker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        handler_mod,
        "RUNTIME_TIMEOUTS",
        RUNTIME_TIMEOUTS.model_copy(
            update={"introspection_heartbeat_interval_seconds": 0.05}
        ),
    )
    calls: list[str] = []

    async def _partitions(topic: str) -> set[int]:
        calls.append(topic)
        if len(calls) == 1:
            raise RuntimeError("metadata refused")
        await asyncio.sleep(60)
        return {0}

    bus = _KafkaLikeBus(AsyncMock(side_effect=_partitions), [])
    warmed = await asyncio.wait_for(
        HandlerRuntimeIntrospectionStartup().boot(bus, _service(bus)), timeout=10
    )
    await bus.close()

    assert warmed == 0
    assert len(calls) == 3, "a failed or slow topic does not stop the next one"


@pytest.mark.asyncio
async def test_control_a_bus_with_no_producer_or_no_service_warms_nothing() -> None:
    bus = EventBusInmemory()
    assert await HandlerRuntimeIntrospectionStartup().boot(bus, _service(bus)) == 0
    kafka_like = _KafkaLikeBus(AsyncMock(), [])
    assert await HandlerRuntimeIntrospectionStartup().boot(kafka_like, None) == 0
    await bus.close()
    await kafka_like.close()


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
