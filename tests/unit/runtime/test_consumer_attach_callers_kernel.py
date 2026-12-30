# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The kernel builds both callers with one node, with and without Kafka (OMN-28648).

The real ``bootstrap()`` runs with the transport, the runtime process and the
health server stood in for. What the kernel hands the gate and the monitor is
recorded at their constructors.
"""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.nodes.node_consumer_attach_verdict_compute.handlers.handler_consumer_attach_verdict import (
    HandlerConsumerAttachVerdictCompute,
)
from omnibase_infra.protocols.protocol_consumer_attach_verdict import (
    ProtocolConsumerAttachVerdict,
)
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts
from omnibase_infra.runtime.health.contract_attach_readiness_gate import (
    ContractAttachReadinessGate,
)
from omnibase_infra.runtime.service_kernel import bootstrap
from omnibase_infra.services.health_checker import ServiceHealth
from omnibase_infra.services.service_runtime_health_monitor import (
    ServiceRuntimeHealthMonitor,
    load_consumer_attach_verdict,
)
from tests.conftest import check_service_registry_available
from tests.helpers.application_db_topology import configure_projection_dsns
from tests.unit.runtime.conftest import force_inmemory_runtime_config

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        not check_service_registry_available(),
        reason="service_registry unavailable (omnibase_core circular import)",
    ),
]

_KERNEL = "omnibase_infra.runtime.service_kernel"
_MONITOR = "omnibase_infra.services.service_runtime_health_monitor"


class _Seen:
    def __init__(self) -> None:
        self.gates: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []
        self.monitors: list[tuple[Any, dict[str, Any]]] = []
        self.health_body = ""


def _recorders(seen: _Seen, *, monitor_fails: bool) -> tuple[type, type]:
    real_gate: Any = ContractAttachReadinessGate
    real_monitor: Any = ServiceRuntimeHealthMonitor

    class _Gate(real_gate):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            seen.gates.append((self, args, kwargs))

    class _Monitor(real_monitor):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            if monitor_fails:
                raise RuntimeError("monitor cannot start")
            super().__init__(*args, **kwargs)
            seen.monitors.append((self, kwargs))

        async def start(self) -> None:
            return None

    return _Gate, _Monitor


async def _boot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    kafka: bool,
    monitor_fails: bool = False,
    probe_health: bool = False,
    expected_exit: int = 0,
) -> _Seen:
    seen = _Seen()
    gate_class, monitor_class = _recorders(seen, monitor_fails=monitor_fails)
    force_inmemory_runtime_config(monkeypatch, tmp_path)
    configure_projection_dsns(monkeypatch)
    monkeypatch.delenv("OMNIBASE_INFRA_DB_URL", raising=False)
    # The integration conftest allows only its own brokers.
    monkeypatch.delenv("KAFKA_BROKER_ALLOWLIST", raising=False)
    monkeypatch.setenv("ONEX_ENVIRONMENT", "onexenv")
    monkeypatch.setenv("KAFKA_ENVIRONMENT", "kafkaenv")
    monkeypatch.setenv("KAFKA_INSTANCE_ID", "boot-inst")
    bus = EventBusInmemory(environment="local", group="omn28648")
    await bus.start()

    runtime = MagicMock()
    runtime.start = AsyncMock()
    runtime.stop = AsyncMock()
    runtime.health_check = AsyncMock(
        return_value={"healthy": True, "degraded": False, "is_running": True}
    )
    runtime.readiness_check = AsyncMock(return_value={"ready": True})
    runtime.input_topic = "requests"
    runtime.output_topic = "responses"

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    real_health: Any = ServiceHealth
    servers: list[Any] = []

    def health_server(*args: Any, **kwargs: Any) -> Any:
        server = real_health(runtime=runtime, port=port, host="127.0.0.1")
        servers.append(server)
        return server

    async def before_shutdown() -> None:
        # Boot step 0 waits on an event too, before the health server listens.
        if not (probe_health and seen.monitors and servers and servers[0].is_running):
            return
        monitor = seen.monitors[0][0]
        with patch(f"{_MONITOR}._list_consumer_group_snapshots", return_value=[]):
            event = await monitor.run_once()
        async with (
            aiohttp.ClientSession() as session,
            session.get(f"http://127.0.0.1:{port}/health") as response,
        ):
            seen.health_body = await response.text()
        assert str(event.correlation_id)

    patches = [
        patch(
            "omnibase_infra.backends.auto_configure.select_event_bus",
            return_value=bus,
        ),
        patch(f"{_KERNEL}.RuntimeHostProcess", return_value=runtime),
        patch(
            "omnibase_infra.services.health_checker.ServiceHealth",
            side_effect=health_server,
        ),
        patch(f"{_KERNEL}.asyncio.Event"),
        patch(f"{_KERNEL}.ContractAttachReadinessGate", gate_class),
        patch(f"{_MONITOR}.ServiceRuntimeHealthMonitor", monitor_class),
    ]
    if kafka:
        monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "broker.invalid:9092")
        patches.append(
            patch(
                f"{_KERNEL}._resolve_event_bus_transport",
                return_value=("kafka", "stood in by the test"),
            )
        )
    else:
        monkeypatch.delenv("KAFKA_BOOTSTRAP_SERVERS", raising=False)
    started = [p.start() for p in patches]
    try:
        started[3].return_value.wait = AsyncMock(side_effect=before_shutdown)
        exit_code = await bootstrap()
    finally:
        for p in reversed(patches):
            p.stop()
        await bus.close()
    assert exit_code == expected_exit
    return seen


def _assert_gate_grades(gate: Any) -> None:
    status = gate.status()
    assert getattr(status, "failure", None) is None
    assert gate.required_contract_names
    assert set(status.required_contracts) <= gate.required_contract_names


def _verdict_of(kwargs: dict[str, Any]) -> Any:
    return kwargs["attach_verdict"]


@pytest.mark.asyncio
async def test_an_inmemory_boot_gives_the_gate_the_node(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mock_wire_infrastructure: MagicMock,
) -> None:
    seen = await _boot(monkeypatch, tmp_path, kafka=False)

    assert not seen.monitors
    ((gate, args, kwargs),) = seen.gates
    verdict = _verdict_of(kwargs)
    assert isinstance(verdict, ProtocolConsumerAttachVerdict)
    assert isinstance(verdict, HandlerConsumerAttachVerdictCompute)
    facts = args[0] if args else kwargs["contracts"]
    assert facts
    assert all(hasattr(f, "subscribe_topics") for f in facts)
    # Judged against the contracts on disk, not against the facts themselves.
    declared = {c.name: c for c in discover_contracts().contracts}
    never_attached = {
        name
        for name, c in declared.items()
        if (c.event_bus and c.event_bus.plugin_managed) or c.handler_routing is None
    }
    assert never_attached & {f.name for f in facts}, "nothing to judge"
    assert not never_attached & gate.required_contract_names
    for f in facts:
        c = declared[f.name]
        assert f.plugin_managed == bool(c.event_bus and c.event_bus.plugin_managed)
        assert f.has_handler_routing == (c.handler_routing is not None)
    _assert_gate_grades(gate)


@pytest.mark.asyncio
async def test_a_kafka_boot_shares_one_node_and_hands_resolved_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mock_wire_infrastructure: MagicMock,
) -> None:
    seen = await _boot(monkeypatch, tmp_path, kafka=True, probe_health=True)

    ((_, monitor_kwargs),) = seen.monitors
    ((gate, _, gate_kwargs),) = seen.gates
    assert _verdict_of(monitor_kwargs) is _verdict_of(gate_kwargs)
    assert monitor_kwargs["environment"] == "kafkaenv"
    assert monitor_kwargs["instance_id"] == "boot-inst"
    _assert_gate_grades(gate)
    assert "topic_coverage" in seen.health_body, "the monitor's event is not on /health"


@pytest.mark.asyncio
async def test_a_monitor_that_fails_to_start_leaves_the_gate_grading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mock_wire_infrastructure: MagicMock,
) -> None:
    seen = await _boot(monkeypatch, tmp_path, kafka=True, monitor_fails=True)

    assert not seen.monitors
    ((gate, _, kwargs),) = seen.gates
    assert isinstance(_verdict_of(kwargs), HandlerConsumerAttachVerdictCompute)
    _assert_gate_grades(gate)


@pytest.mark.parametrize("kafka", [False, True])
@pytest.mark.asyncio
async def test_a_verdict_contract_that_cannot_be_read_stops_the_boot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mock_wire_infrastructure: MagicMock,
    caplog: pytest.LogCaptureFixture,
    kafka: bool,
) -> None:
    # The loader finds the contract beside the monitor; here there is none.
    monkeypatch.setattr(
        f"{_MONITOR}.__file__", str(tmp_path / "gone" / "services" / "monitor.py")
    )
    load_consumer_attach_verdict.cache_clear()
    try:
        seen = await _boot(monkeypatch, tmp_path, kafka=kafka, expected_exit=1)
    finally:
        load_consumer_attach_verdict.cache_clear()

    assert not seen.monitors
    assert not seen.gates
    assert str(tmp_path / "gone" / "nodes") in caplog.text
