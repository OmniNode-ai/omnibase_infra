# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A dormant audit consumer starts with the result applier the boot would derive (OMN-21592).

The lab dev runtime of 2026-12-28 logged ``did not wire: no result applier is wired`` for
``node_build_loop_projection_compute`` on every wake. The boot derives an applier from the
contract's ``intent_consumption.intent_routing_table``; the lazy start transaction passed none,
so no dormant audit or projection consumer could start. The two real contracts are read from
disk; only the effect node's handler is a double, so no database is opened.
"""

from __future__ import annotations

import ast
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from omnibase_core.container import ModelONEXContainer
from omnibase_core.protocols.event_bus.protocol_event_bus_subscriber import (
    ProtocolEventBusSubscriber,
)
from omnibase_infra.event_bus.model_topic_readiness_config import (
    ModelTopicReadinessConfig,
)
from omnibase_infra.event_bus.models.model_event_headers import ModelEventHeaders
from omnibase_infra.handlers import handler_lazy_start_ingress as ingress_module
from omnibase_infra.handlers import lazy_start_boot_split
from omnibase_infra.handlers import (
    lazy_start_runtime_transaction as transaction_module,
)
from omnibase_infra.handlers.contract_result_appliers import (
    ResultApplierDerivation,
    StartupWiringInputs,
)
from omnibase_infra.handlers.lazy_start_boot_split import (
    StoreLazyStartDormant,
    boot_wiring_inputs,
)
from omnibase_infra.handlers.lazy_start_front_door import LazyStartFrontDoor
from omnibase_infra.handlers.lazy_start_runtime_transaction import (
    LazyStartRuntimeTransaction,
)
from omnibase_infra.models.lazy_start import ModelLazyStartPolicy
from omnibase_infra.nodes.node_build_loop_projection_compute.models.model_payload_build_loop_append import (
    ModelPayloadBuildLoopAppend,
)
from omnibase_infra.protocols.protocol_lazy_start_bus import ProtocolLazyStartBus
from omnibase_infra.runtime import service_kernel
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    _is_raw_event_projection_contract,
)
from tests.unit.runtime.test_lazy_start_first_request import (
    CallLog,
    RecordingBus,
    RecordingProvisioner,
)

pytestmark = pytest.mark.unit

NAME = "node_build_loop_projection_compute"
EFFECT = "node_build_loop_write_effect"
NODES = Path(__file__).resolve().parents[3] / "src/omnibase_infra/nodes"


class _RecordingWriteEffect:
    """Stands in for the write effect's handler and keeps what it was handed."""

    def __init__(self) -> None:
        self.written: list[ModelPayloadBuildLoopAppend] = []
        self.shut_down = False

    async def initialize(self, config: dict[str, object]) -> None:
        return None

    async def shutdown(self) -> None:
        self.shut_down = True

    async def handle(self, request: ModelPayloadBuildLoopAppend) -> None:
        self.written.append(request)


def _door(
    bus: RecordingBus, log: CallLog, effect: _RecordingWriteEffect
) -> tuple[LazyStartFrontDoor, str]:
    manifest = discover_contracts_from_paths(
        [NODES / NAME / "contract.yaml", NODES / EFFECT / "contract.yaml"]
    )
    assert manifest.total_errors == 0
    by_name = {c.name: c for c in manifest.contracts}
    contract = by_name[NAME]
    assert contract.event_bus is not None
    inputs = StartupWiringInputs(
        derivation=ResultApplierDerivation(
            event_bus=bus,
            container=ModelONEXContainer(),
            database_dsn="postgresql://fixture",
            output_topic="onex.evt.platform.lazy-applier-output.v1",
            correlation_id=uuid4(),
            is_raw_event_projection=_is_raw_event_projection_contract,
            build_effect_handler=lambda _ref: effect,
        ),
        effect_contracts=tuple(manifest.contracts),
    )
    transaction = LazyStartRuntimeTransaction(
        {NAME: contract},
        cast("ProtocolLazyStartBus", bus),
        "local",
        RecordingProvisioner(log),
        ModelONEXContainer(),
        ModelTopicReadinessConfig(),
        startup_inputs=inputs,
    )
    policy = ModelLazyStartPolicy(
        ingress_contract="node_ingress_fixture", max_retries=0
    )
    door = LazyStartFrontDoor(transaction, {NAME: contract}, policy, {})
    return door, contract.event_bus.subscribe_topics[0]


@pytest.mark.asyncio
async def test_a_dormant_audit_consumer_starts_and_writes_its_intent() -> None:
    StoreLazyStartDormant.clear()
    log = CallLog()
    bus = RecordingBus(log)
    effect = _RecordingWriteEffect()
    door, topic = _door(bus, log, effect)

    await door.wake(NAME)  # raised "no result applier is wired" before the fix

    assert topic in bus.live
    await bus.publish(
        topic,
        None,
        json.dumps({"run_id": "run-1"}).encode(),
        ModelEventHeaders(
            source="test",
            event_type="build-loop-orchestrator-completed",
            correlation_id=uuid4(),
            timestamp=datetime.now(UTC),
        ),
    )
    assert [p.run_id for p in effect.written] == ["run-1"]


@pytest.mark.asyncio
async def test_a_failed_attach_shuts_down_the_effect_handler_the_start_built() -> None:
    StoreLazyStartDormant.clear()
    log = CallLog()
    effect = _RecordingWriteEffect()
    bus = RecordingBus(log)
    door, topic = _door(bus, log, effect)
    bus.fail_attach = {topic}

    with pytest.raises(RuntimeError, match="did not attach"):
        await door.wake(NAME)

    assert effect.shut_down
    assert not bus.live


@pytest.mark.asyncio
async def test_a_failed_build_shuts_down_the_effect_handler_the_start_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    StoreLazyStartDormant.clear()
    log = CallLog()
    effect = _RecordingWriteEffect()
    bus = RecordingBus(log)
    door, _topic = _door(bus, log, effect)

    async def _refuse(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("wiring refused")

    monkeypatch.setattr(transaction_module, "wire_from_manifest", _refuse)

    with pytest.raises(RuntimeError, match="wiring refused"):
        await door.wake(NAME)

    assert effect.shut_down
    assert not bus.live


def test_the_kernel_records_its_startup_inputs_before_it_wires() -> None:
    """The ingress reads the recorded inputs while the boot wiring constructs it.

    ``boot_manifest`` clears them, so the kernel must record after it and before
    ``wire_from_manifest``, and hand the same object to the host.
    """
    assert service_kernel.lazy is lazy_start_boot_split
    tree = ast.parse(Path(service_kernel.__file__).read_text(encoding="utf-8"))
    lines: dict[str, list[int]] = {}
    assigned: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            lines.setdefault(ast.unparse(node.func), []).append(node.lineno)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            for target in node.targets:
                assigned[ast.unparse(target)] = ast.unparse(node.value.func)

    assert assigned.get("sent_wiring_inputs") == "lazy.boot_wiring_inputs"
    (cleared,) = lines["lazy.boot_manifest"]
    (recorded,) = lines["lazy.boot_wiring_inputs"]
    (wired,) = lines["wire_from_manifest"]
    assert cleared < recorded < wired


@pytest.mark.asyncio
async def test_the_ingress_hands_the_recorded_startup_inputs_to_the_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    StoreLazyStartDormant.clear()
    StoreLazyStartDormant.record(
        ModelLazyStartPolicy(ingress_contract="node_ingress_fixture"), (), None, ()
    )
    inputs = boot_wiring_inputs(StartupWiringInputs())
    built: dict[str, object] = {}

    class _Capturing:
        def __init__(self, *args: object, **kwargs: object) -> None:
            built.update(kwargs)

    monkeypatch.setattr(ingress_module, "LazyStartRuntimeTransaction", _Capturing)
    monkeypatch.setattr(ingress_module, "install_publish_gate", lambda *_a, **_k: True)
    container = ModelONEXContainer()
    assert container.service_registry is not None
    key: type[object] = ProtocolEventBusSubscriber
    await container.service_registry.register_instance(key, MagicMock())

    ingress_module.HandlerLazyStartIngress(container)

    assert built.get("startup_inputs") is inputs
    StoreLazyStartDormant.clear()
