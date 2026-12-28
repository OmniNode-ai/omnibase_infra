# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A contract start-up wires is wired the same way when it is sent (OMN-28534).

Every contract file of the packages under judgement is wired once as the kernel
wires it and once through the sent path, with the same stand-ins. A contract
start-up does not wire with those stand-ins is counted as not judged, which is
no pass. ``ONEX_SENT_PARITY_ROOTS`` adds the source folders of other installed
packages to the ones judged.
"""

from __future__ import annotations

import asyncio
import inspect
import os
from collections import Counter
from pathlib import Path
from uuid import uuid4

import pytest
import yaml

from omnibase_core.models.core.model_deployment_topology import (
    ModelDeploymentTopology,
)
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.handlers.contract_result_appliers import (
    ResultApplierDerivation,
    StartupWiringInputs,
)
from omnibase_infra.runtime.auto_wiring.discovery import _parse_contract
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    _import_handler_class,
    _is_raw_event_projection_contract,
    wire_from_manifest,
)
from omnibase_infra.runtime.auto_wiring.models import (
    ModelAutoWiringManifest,
    ModelDiscoveredContract,
)
from omnibase_infra.runtime.auto_wiring.report import (
    EnumWiringOutcome,
    ModelAutoWiringReport,
)
from omnibase_infra.runtime.enums.enum_materialization_status import (
    EnumMaterializationStatus,
)
from omnibase_infra.runtime.kafka_contract_source import KafkaContractSource
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine
from omnibase_infra.runtime.service_kernel import _build_runtime_handler_dependencies
from omnibase_infra.topology import load_topology_profile

pytestmark = pytest.mark.integration

_REPO = Path(__file__).resolve().parents[3]
_NAMED = (
    "node_baselines_batch_compute",
    "node_dlq_replay_effect",
    "node_runtime_manifest_reducer",
)


class _Pool:
    """Stands in for a database pool; nothing here opens a connection."""


async def _publish(*args: object, **kwargs: object) -> bool:
    return True


def _roots() -> list[Path]:
    extra = os.environ.get("ONEX_SENT_PARITY_ROOTS", "")
    return [
        _REPO / "src/omnibase_infra",
        *(Path(p) for p in extra.split(os.pathsep) if p),
    ]


def _files() -> list[Path]:
    return sorted(
        path
        for root in _roots()
        for pattern in ("contract.yaml", "handler_contract.yaml")
        for path in root.rglob(pattern)
    )


def _dependencies() -> dict[str, dict[str, object]] | None:
    return _build_runtime_handler_dependencies(
        _Pool(),
        "localhost:1",
        savings_correlation_pool=_Pool(),
        savings_correlation_publisher=_publish,
    )


async def _startup_inputs(
    contract: ModelDiscoveredContract,
    effects: tuple[ModelDiscoveredContract, ...],
    bus: EventBusInmemory,
    dependencies: dict[str, dict[str, object]] | None,
) -> StartupWiringInputs:
    """What the kernel holds for a manifest of this one contract."""
    derivation = ResultApplierDerivation(
        event_bus=bus,
        container=None,
        database_dsn=os.environ["OMNIBASE_INFRA_DB_URL"],
        output_topic="onex.evt.platform.parity-output.v1",
        correlation_id=uuid4(),
        is_raw_event_projection=_is_raw_event_projection_contract,
        build_effect_handler=lambda ref: _import_handler_class(ref.module, ref.name)(
            None, os.environ["OMNIBASE_INFRA_DB_URL"]
        ),
    )
    appliers: dict[str, object] = {}
    derivation.from_published_events((contract,), appliers, set())
    await derivation.from_intent_routing((contract,), appliers, effects)
    return StartupWiringInputs(
        result_appliers=appliers,
        explicit_dependencies=dependencies,
        derivation=derivation,
        effect_contracts=effects,
    )


async def _start_up(
    contract: ModelDiscoveredContract,
    effects: tuple[ModelDiscoveredContract, ...],
    bus: EventBusInmemory,
    dependencies: dict[str, dict[str, object]] | None,
    topology: ModelDeploymentTopology,
) -> tuple[StartupWiringInputs, ModelAutoWiringReport]:
    """Wire one contract as the kernel does."""
    inputs = await _startup_inputs(contract, effects, bus, dependencies)
    report = await wire_from_manifest(
        ModelAutoWiringManifest(contracts=(contract,)),
        MessageDispatchEngine(),
        event_bus=bus,
        environment="test",
        result_appliers_by_contract=inputs.result_appliers,
        materialized_explicit_dependencies=dependencies,
        topology=topology,
    )
    return inputs, report


@pytest.fixture
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(_REPO)
    monkeypatch.delenv("ONEX_WIRING_STRICT_MODE", raising=False)
    monkeypatch.setenv("OMNIBASE_INFRA_DB_URL", "postgresql://u@localhost:1/x")


async def test_no_database_needed_startup_and_sent_paths_agree(
    stand_ins: None,
) -> None:
    topology = load_topology_profile("local")
    dependencies = _dependencies()
    contracts: dict[Path, ModelDiscoveredContract] = {}
    not_judged: dict[str, str] = {}
    for path in _files():
        (parsed,) = await asyncio.gather(
            asyncio.to_thread(
                _parse_contract,
                contract_path=path,
                entry_point_name="kafka",
                package_name="dynamic",
                package_version="",
            ),
            return_exceptions=True,
        )
        if isinstance(parsed, BaseException):
            not_judged[str(path)] = f"unreadable: {type(parsed).__name__}"
        else:
            contracts[path] = parsed
    effects = tuple(contracts.values())

    judged: list[str] = []
    differences: dict[str, str] = {}
    for path, contract in contracts.items():
        root = next(r for r in _roots() if path.is_relative_to(r))
        label = path.parent.relative_to(root.parent).as_posix()
        bus = EventBusInmemory(environment="test", group=f"parity-{uuid4()}")
        await bus.start()
        try:
            (wired,) = await asyncio.gather(
                _start_up(contract, effects, bus, dependencies, topology),
                return_exceptions=True,
            )
            if isinstance(wired, BaseException):
                not_judged[label] = f"start-up raised {type(wired).__name__}"
                continue
            inputs, report = wired
            started = report.results[0]
            if started.outcome is not EnumWiringOutcome.WIRED:
                not_judged[label] = (
                    f"start-up {started.outcome.value}: {started.reason}"
                )
                continue
            judged.append(label)

            source = KafkaContractSource(environment="test")
            if not source.on_contract_registered(
                node_name=contract.name,
                contract_yaml=path.read_text(encoding="utf-8"),
                correlation_id=uuid4(),
            ):
                differences[label] = "refused by the parser when sent"
                continue
            engine = MessageDispatchEngine()
            engine.freeze()
            load = source.materialize_cached_contract
            extra: dict[str, object] = {}
            if "startup_inputs" in inspect.signature(load).parameters:
                # A sent contract derives its own applier from the same parts.
                extra["startup_inputs"] = StartupWiringInputs(
                    explicit_dependencies=dependencies,
                    derivation=inputs.derivation,
                    effect_contracts=effects,
                )
            sent = await load(
                node_name=contract.name,
                dispatch_engine=engine,
                event_bus=bus,
                environment="test",
                topology=topology,
                **extra,
            )
            if sent.status is not EnumMaterializationStatus.MATERIALIZED:
                reason = sent.reason.value if sent.reason else ""
                differences[label] = f"refused: {reason} {getattr(sent, 'detail', '')}"
            elif (
                sorted(sent.registered_handlers),
                sorted(sent.subscribed_topics),
            ) != (
                sorted(started.dispatchers_registered),
                sorted(started.topics_subscribed),
            ):
                differences[label] = "other dispatchers or topics"
        finally:
            await bus.close()

    reasons = Counter(r.split(":")[0] for r in not_judged.values())
    print(f"files={len(_files())} judged={len(judged)} not_judged={len(not_judged)}")
    print(f"not_judged_by_kind={dict(reasons)}")
    for name, why in sorted(not_judged.items()):
        print(f"NOT-JUDGED {name}: {why[:200]}")
    for name, why in sorted(differences.items()):
        print(f"DIFFERS {name}: {why[:200]}")
    named = {f"omnibase_infra/nodes/{name}" for name in _NAMED}
    assert named <= set(judged), sorted(named - set(judged))
    assert differences == {}
