# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The kernel wires the real manifest onto a bus that recovers from a lost broker.

``bootstrap`` runs for real up to the runtime start: it builds the event bus,
discovers the installed contracts and calls ``wire_from_manifest`` with its own
arguments (OMN-18925). Only the broker, the database connection,
the container's infrastructure services, the runtime host and the health listener
are stand-ins. The bus that wiring
received is then cut off from Kafka with its recovery worker dead, and one
supervisor tick has to start a new one.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from omnibase_infra.errors import InfraConnectionError
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.handlers.contract_result_appliers import ResultApplierDerivation
from omnibase_infra.handlers.event_bus_recovering import EventBusRecovering
from omnibase_infra.handlers.handler_db import HandlerDb
from omnibase_infra.runtime import service_kernel
from omnibase_infra.runtime.auto_wiring import wire_from_manifest
from omnibase_infra.runtime.auto_wiring.handler_wiring import _import_handler_class
from omnibase_infra.runtime.auto_wiring.models import ModelAutoWiringManifest
from omnibase_infra.runtime.auto_wiring.report import ModelAutoWiringReport
from omnibase_infra.runtime.registry import RegistryProtocolBinding

pytestmark = pytest.mark.integration


def _kafka_runtime_config(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    (root / "runtime").mkdir(parents=True)
    (root / "runtime" / "runtime_config.yaml").write_text(
        'name: "runtime_config"\n'
        'description: "Kafka runtime config for the wiring boot (OMN-18925)"\n'
        'input_topic: "requests"\n'
        'output_topic: "responses"\n'
        'group_id: "onex-runtime"\n'
        "event_bus:\n"
        '  type: "kafka"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("ONEX_CONTRACTS_DIR", str(root))
    monkeypatch.setenv("KAFKA_ENVIRONMENT", "dev")
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:1")
    monkeypatch.setenv("KAFKA_BROKER_ALLOWLIST", "localhost:")
    monkeypatch.setenv("RUNTIME_PROFILE", "main")
    for name in (
        "OMNIBASE_INFRA_DB_URL",
        "INFISICAL_ADDR",
        "ONEX_RUNTIME_NODE_SELECTION",
        "ONEX_RUNTIME_FOLDED_PROFILES",
        "ONEX_DATABASE_TOPOLOGY_PROFILE",
    ):
        monkeypatch.delenv(name, raising=False)


async def test_kernel_wired_bus_replaces_a_dead_recovery_worker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _kafka_runtime_config(monkeypatch, tmp_path)
    server_up = True
    seen: dict[str, object] = {}

    async def start(self: EventBusKafka) -> None:
        if not server_up:
            raise InfraConnectionError("broker unavailable")
        self._started = True
        self._shutdown = False
        self._producer = MagicMock(_closed=False, stop=AsyncMock())

    async def publish(self: EventBusKafka, *args: object, **kwargs: object) -> None:
        if not server_up:
            raise InfraConnectionError("Failed to publish after 4 attempts")

    async def subscribe(self: EventBusKafka, *args: object, **kwargs: object) -> object:
        return AsyncMock()

    async def wire(**kwargs: Any) -> ModelAutoWiringReport:
        report = await wire_from_manifest(**kwargs)
        seen["bus"] = kwargs["event_bus"]
        seen["manifest"] = kwargs["manifest"]
        seen["report"] = report
        return report

    async def cut_the_broker() -> None:
        """Runs where the runtime starts: after wiring, with the bus alive."""
        nonlocal server_up
        bus = cast("EventBusRecovering", seen["bus"])
        server_up = False
        with pytest.raises(InfraConnectionError):
            await bus.publish("events", None, b"x")
        dead = bus._recovery_task
        dead.cancel()
        with pytest.raises(asyncio.CancelledError):
            await dead
        await bus._check_assignments()
        worker = bus._recovery_task
        seen["new_worker"] = worker is not dead and not worker.done()

    async def resolve(service_class: type) -> object:
        if service_class is RegistryProtocolBinding:
            return registry
        return MagicMock()

    def derivation(**kwargs: Any) -> ResultApplierDerivation:
        # Projection consumers wire only when a database is named. Naming it
        # in the environment would make the registration plugin connect too.
        dsn = "postgresql://u:p@localhost:1/db"
        kwargs["database_dsn"] = dsn
        kwargs["build_effect_handler"] = lambda ref: _import_handler_class(
            ref.module, ref.name
        )(kwargs["container"], dsn)
        return ResultApplierDerivation(**kwargs)

    registry = RegistryProtocolBinding()
    container = MagicMock()
    container.service_registry.resolve_service = resolve
    container.service_registry.register_instance = AsyncMock(return_value="id")
    runtime = MagicMock(input_topic="requests", output_topic="responses")
    runtime.start = AsyncMock(side_effect=cut_the_broker)
    runtime.stop = AsyncMock()
    health = MagicMock(is_running=True, start=AsyncMock(), stop=AsyncMock())

    monkeypatch.setattr(HandlerDb, "initialize", AsyncMock())
    monkeypatch.setattr(EventBusKafka, "start", start)
    monkeypatch.setattr(EventBusKafka, "publish", publish)
    monkeypatch.setattr(EventBusKafka, "subscribe", subscribe)
    with (
        patch.object(service_kernel, "ModelONEXContainer", return_value=container),
        patch.object(service_kernel, "ResultApplierDerivation", new=derivation),
        patch.object(
            service_kernel,
            "wire_infrastructure_services",
            AsyncMock(return_value={"services": []}),
        ),
        patch.object(service_kernel, "RuntimeHostProcess", return_value=runtime),
        patch(
            "omnibase_infra.services.health_checker.ServiceHealth",
            return_value=health,
        ),
        patch("omnibase_infra.runtime.auto_wiring.wire_from_manifest", new=wire),
        patch.object(service_kernel.asyncio, "Event") as event,
    ):
        event.return_value.wait = AsyncMock(return_value=None)
        exit_code = await service_kernel.bootstrap()

    assert exit_code == 0
    report = seen["report"]
    assert isinstance(report, ModelAutoWiringReport)
    assert report.total_wired > 0
    manifest = seen["manifest"]
    assert isinstance(manifest, ModelAutoWiringManifest)
    assert len(report.results) == manifest.total_discovered
    assert report.total_failed == 0, [
        (r.contract_name, r.reason) for r in report.results if r.outcome == "failed"
    ]
    assert seen["new_worker"] is True
