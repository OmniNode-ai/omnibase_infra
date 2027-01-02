# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One copy of an effects-profile runtime for the OMN-28296 two-copies case.

Started by ``test_two_effects_runtimes_no_loss_no_double_omn28296.py``. It does
what the kernel does: the recovering Kafka bus, the manifest filtered to the
``effects`` profile, ``wire_from_manifest`` over a contract read from disk, and
on SIGTERM ``drain_for_stop`` before the bus closes. The handler stands in for
an effect: it records its start in the store, works for a while and records its
finish, so a command run twice leaves two start rows.

It prints ``held=<partitions of the command topic>`` on every change and
``ready`` once the bus reports ready.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import signal
import socket
import sys
from pathlib import Path
from uuid import UUID

import asyncpg
from pydantic import BaseModel, ConfigDict

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.event_bus.topic_constants import (
    derive_event_type_alias_for_topic,
)
from omnibase_infra.handlers.event_bus_recovering import EventBusRecovering
from omnibase_infra.models.model_event_bus_recovery_config import (
    ModelEventBusRecoveryConfig,
)
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest
from omnibase_infra.runtime.auto_wiring.models.model_auto_wiring_manifest import (
    ModelAutoWiringManifest,
)
from omnibase_infra.runtime.auto_wiring.models.model_contract_version import (
    ModelContractVersion,
)
from omnibase_infra.runtime.auto_wiring.models.model_discovered_contract import (
    ModelDiscoveredContract,
)
from omnibase_infra.runtime.auto_wiring.models.model_event_bus_wiring import (
    ModelEventBusWiring,
)
from omnibase_infra.runtime.auto_wiring.models.model_handler_ref import ModelHandlerRef
from omnibase_infra.runtime.auto_wiring.models.model_handler_routing import (
    ModelHandlerRouting,
)
from omnibase_infra.runtime.auto_wiring.models.model_handler_routing_entry import (
    ModelHandlerRoutingEntry,
)
from omnibase_infra.runtime.auto_wiring.profile_ownership import (
    filter_manifest_for_runtime_profile,
)
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

MODULE = "tests.integration.event_bus.omn28296_effects_runtime"
CONTRACT_NAME = "node_omn28296_slow_effect"


class ModelSlowCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command_id: UUID
    work_seconds: float


class ModelSlowDone(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command_id: UUID
    worker: str


class HandlerSlowEffect:
    """Record the start, do the work, record the finish."""

    async def handle(self, request: ModelSlowCommand) -> ModelSlowDone:
        worker = os.environ["OMN28296_WORKER"]
        await _record(request.command_id, worker, "start")
        await asyncio.sleep(request.work_seconds)
        await _record(request.command_id, worker, "finish")
        return ModelSlowDone(command_id=request.command_id, worker=worker)


async def _record(command_id: UUID, worker: str, step: str) -> None:
    connection = await asyncpg.connect(os.environ["OMN28296_STORE_DSN"])
    try:
        await connection.execute(
            "INSERT INTO omn28296_runs (command_id, worker, step) VALUES ($1, $2, $3)",
            command_id,
            worker,
            step,
        )
    finally:
        await connection.close()


async def main(
    bootstrap: str, contract_path: Path, environment: str, command_topic: str
) -> None:
    worker = os.environ["OMN28296_WORKER"]
    # Two pods have two host names, so two static member ids.
    socket.gethostname = lambda: f"omn28296-effects-{worker}"
    local = EventBusInmemory(max_history=10)
    bus = EventBusRecovering(
        config=ModelKafkaEventBusConfig(
            bootstrap_servers=bootstrap,
            environment="local",
            timeout_seconds=30,
        ),
        recovery=ModelEventBusRecoveryConfig.from_contract(),
        local_bus=local,
        local_start=local.start,
        local_close=local.close,
        local_health_check=local.health_check,
        alarm_topic="runtime-bus",
        consumer_group="omn28296-effects",
    )
    await bus.start()

    owned = filter_manifest_for_runtime_profile(
        ModelAutoWiringManifest(
            contracts=(
                ModelDiscoveredContract(
                    name=CONTRACT_NAME,
                    node_type="EFFECT_GENERIC",
                    contract_version=ModelContractVersion(major=1, minor=0, patch=0),
                    contract_path=contract_path,
                    entry_point_name=CONTRACT_NAME,
                    package_name="omnibase_infra",
                    runtime_profiles=("effects",),
                    event_bus=ModelEventBusWiring(
                        subscribe_topics=(command_topic,),
                        publish_topics=_publish_topics(contract_path),
                    ),
                    handler_routing=ModelHandlerRouting(
                        routing_strategy="payload_type_match",
                        handlers=(
                            ModelHandlerRoutingEntry(
                                handler=ModelHandlerRef(
                                    name="HandlerSlowEffect", module=MODULE
                                ),
                                event_model=ModelHandlerRef(
                                    name="ModelSlowCommand", module=MODULE
                                ),
                                event_type=derive_event_type_alias_for_topic(
                                    command_topic
                                ),
                            ),
                        ),
                    ),
                ),
            )
        ),
        os.environ["RUNTIME_PROFILE"],
    ).manifest
    assert [c.name for c in owned.contracts] == [CONTRACT_NAME], owned
    engine = MessageDispatchEngine()
    await wire_from_manifest(owned, engine, event_bus=bus, environment=environment)
    engine.freeze()

    stopped = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stopped.set)
    reporter = asyncio.create_task(_report(bus))
    await stopped.wait()
    reporter.cancel()
    await bus.drain_for_stop()
    await bus.close()


def _publish_topics(contract_path: Path) -> tuple[str, ...]:
    lines = contract_path.read_text(encoding="utf-8").splitlines()
    return tuple(
        line.split("topic:", 1)[1].strip()
        for line in lines
        if line.strip().startswith("topic:")
    )


async def _report(bus: EventBusRecovering) -> None:
    held, ready = -1, False
    while True:
        now = sum(len(c.assignment()) for c in bus._group_consumers.values())
        if now != held:
            held = now
            print(f"held={held}", flush=True)
        if not ready and (await bus.get_readiness_status()).is_ready:
            ready = True
            print("ready", flush=True)
        await asyncio.sleep(0.2)


if __name__ == "__main__":
    # Imported under its package name so the wiring resolves the same classes
    # this process runs, not a second ``__main__`` copy of them.
    runtime = importlib.import_module(MODULE)
    asyncio.run(runtime.main(sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]))
