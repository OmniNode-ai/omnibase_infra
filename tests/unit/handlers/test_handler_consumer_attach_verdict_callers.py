# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the callers of the grading node take from beside its handler (OMN-28648).

The facts of a manifest, the group ids the monitor expects and the bus
subscribes, and the monitor the kernel builds.
"""

from __future__ import annotations

from hashlib import sha256
from uuid import uuid4

import pytest

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.nodes.node_consumer_attach_verdict_compute.handlers.handler_consumer_attach_verdict import (
    HandlerConsumerAttachVerdictCompute,
)
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts
from omnibase_infra.runtime.auto_wiring.models import ModelAutoWiringManifest
from omnibase_infra.runtime.health.contract_attach_readiness_gate import (
    attach_contract_facts,
)
from omnibase_infra.services import service_runtime_health_monitor as monitor_module

pytestmark = pytest.mark.unit


def test_the_facts_name_every_contract_of_the_manifest_in_order() -> None:
    found = discover_contracts().contracts
    # A name declared twice keeps both rows.
    manifest = ModelAutoWiringManifest(contracts=(*found, found[0]), errors=())

    facts = attach_contract_facts(manifest)

    assert [fact.name for fact in facts] == [c.name for c in manifest.contracts]


@pytest.mark.parametrize("instance_id", [None, "boot-inst", "i" * 40])
@pytest.mark.parametrize("base_length", [100, 200, 215, 225, 240, 254, 255, 300])
def test_the_monitor_expects_the_group_id_the_bus_subscribes(
    instance_id: str | None, base_length: int
) -> None:
    bus = EventBusKafka(
        config=ModelKafkaEventBusConfig(
            bootstrap_servers="broker.invalid:9092", instance_id=instance_id
        )
    )
    base = "g" * base_length
    for topic in (".".join(("onex", "cmd", "test", "attach", "v1")), "t" * 249):
        subscribed = bus._resolve_effective_group_id(
            base, topic, uuid4(), (topic, base)
        )

        expected = monitor_module.effective_topic_group_id(base, topic, instance_id)

        assert expected == subscribed
        assert len(expected) <= 255


def test_an_explicit_instance_id_keeps_each_callers_own_hash_input() -> None:
    bus = EventBusKafka(
        config=ModelKafkaEventBusConfig(
            bootstrap_servers="broker.invalid:9092", instance_id="configured"
        )
    )
    base = "g" * 300
    topic = ".".join(("onex", "cmd", "test", "attach", "v1"))

    subscribed = bus._resolve_effective_group_id(
        base, topic, uuid4(), (topic, base), instance_id="explicit"
    )
    expected = monitor_module.effective_topic_group_id(base, topic, "explicit")

    # The bus discriminates by the given instance and hashes by the configured
    # one; the monitor uses the given one for both.
    def digest(instance: str) -> str:
        return sha256(f"{base}|{instance}|{topic}".encode()).hexdigest()[:8]

    assert f"_{digest('configured')}.__t." in subscribed
    assert f"_{digest('explicit')}.__t." in expected
    assert len(subscribed) == len(expected) == 255


async def _runtime_monitor() -> monitor_module.ServiceRuntimeHealthMonitor:
    monitor = await monitor_module.ServiceRuntimeHealthMonitor.start_for_runtime(
        event_bus=EventBusInmemory(environment="local", group="omn28648"),
        check_interval_seconds=60.0,
        boot_grace_seconds=7.0,
        attach_verdict=HandlerConsumerAttachVerdictCompute(),
        environment="kafkaenv",
        correlation_id=uuid4(),
    )
    await monitor.stop()
    return monitor


@pytest.mark.parametrize(
    ("value", "resolved"), [(None, None), ("", None), ("boot-inst", "boot-inst")]
)
@pytest.mark.asyncio
async def test_the_kernel_monitor_takes_the_instance_id_of_the_default_bus_config(
    monkeypatch: pytest.MonkeyPatch, value: str | None, resolved: str | None
) -> None:
    monkeypatch.delenv("KAFKA_INSTANCE_ID", raising=False)
    if value is not None:
        monkeypatch.setenv("KAFKA_INSTANCE_ID", value)

    monitor = await _runtime_monitor()

    assert monitor._instance_id == resolved
    assert monitor._instance_id == ModelKafkaEventBusConfig.default().instance_id
    assert monitor._environment == "kafkaenv"
    assert monitor._boot_grace_seconds == 7.0
    assert monitor._check_interval == 60.0


@pytest.mark.asyncio
async def test_the_kernel_monitor_refuses_an_instance_id_the_bus_config_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KAFKA_INSTANCE_ID", "not a valid id!")

    with pytest.raises(Exception) as refused_by_config:
        ModelKafkaEventBusConfig.default()
    with pytest.raises(type(refused_by_config.value)):
        await _runtime_monitor()
