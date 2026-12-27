# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Load a contract sent over the bus through the wiring start-up uses (OMN-28534).

A sent contract that subscribes topics and routes them to handlers is wired
into the dispatch engine exactly as one found on disk at start-up, whether or
not it declares a database. A node contract is read by the parser start-up
uses. A first wire that fails switches off every callback it subscribed, so
none can answer again whatever its stop does, and then releases every
dispatcher, route and subscription it added, and shuts down an effect handler
started for it.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import tempfile
import threading
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast, get_args
from uuid import UUID, uuid4

from omnibase_core.models.primitives.model_semver import ModelSemVer
from omnibase_infra.handlers.contract_result_appliers import (
    StartupWiringInputs,
)
from omnibase_infra.models.event_bus.model_shutdown_drain_setting import (
    ModelShutdownDrainSetting,
)
from omnibase_infra.models.event_bus.model_subscription_gate import (
    ModelSubscriptionGate,
)
from omnibase_infra.models.handlers import LiteralHandlerKind, ModelHandlerDescriptor
from omnibase_infra.models.runtime.model_runtime_node_selection import (
    ENV_RUNTIME_NODE_SELECTION,
)
from omnibase_infra.runtime.enums.enum_materialization_rejection import (
    EnumMaterializationRejection,
)
from omnibase_infra.runtime.enums.enum_materialization_status import (
    EnumMaterializationStatus,
)
from omnibase_infra.runtime.models.model_dynamic_materialization import (
    ModelDynamicMaterializationResult,
)
from omnibase_infra.runtime.runtime_profile import resolve_runtime_profile_name
from omnibase_infra.utils.util_error_sanitization import sanitize_error_message

if TYPE_CHECKING:
    from omnibase_core.models.core.model_deployment_topology import (
        ModelDeploymentTopology,
    )
    from omnibase_core.protocols.event_bus.protocol_event_bus_subscriber import (
        ProtocolEventBusSubscriber,
    )
    from omnibase_core.types import JsonType
    from omnibase_infra.event_bus.models import ModelEventMessage
    from omnibase_infra.models import ModelNodeIdentity
    from omnibase_infra.runtime.auto_wiring.models import ModelDiscoveredContract
    from omnibase_infra.runtime.auto_wiring.models.model_event_bus_wiring import (
        ModelEventBusWiring,
    )
    from omnibase_infra.runtime.auto_wiring.models.model_handler_routing import (
        ModelHandlerRouting,
    )
    from omnibase_infra.runtime.auto_wiring.report import ModelContractWiringResult
    from omnibase_infra.runtime.intent_effects.intent_effect_dispatch_bridge import (
        DispatchTarget,
    )
    from omnibase_infra.runtime.kafka_contract_source import KafkaContractSource
    from omnibase_spi.protocols.runtime import ProtocolDispatchEngine

logger = logging.getLogger(__name__)

_DOTTED_PATH = re.compile(r"(?!None\.)[A-Za-z_]\w*(\.[A-Za-z_]\w*)+")

# Where a sent node contract keeps its own text, to be read as start-up reads it.
SENT_CONTRACT_YAML_KEY = "_sent_contract_yaml"


def takes_startup_wiring(contract_config: Mapping[str, object]) -> bool:
    """Say whether a sent contract is loaded by the start-up wiring.

    A database projection always is. So is a contract that declares both an
    ``event_bus`` and a ``handler_routing``; if it subscribes nothing, the
    source refuses it by name. A contract with no ``event_bus``, and a handler
    contract with no routing, which start-up wires nothing for, keep the
    registry path.
    """
    if contract_config.get("db_io") is not None:
        return True
    routed = contract_config.get("handler_routing")
    if routed is None and SENT_CONTRACT_YAML_KEY in contract_config:
        routed = contract_config.get("handler")
    return isinstance(contract_config.get("event_bus"), Mapping) and isinstance(
        routed, Mapping
    )


def is_node_contract(contract_data: object) -> bool:
    """Say whether this is a node ``contract.yaml``, the shape start-up boots."""
    return (
        isinstance(contract_data, Mapping)
        and "node_type" in contract_data
        and ("handler_id" not in contract_data or "handler_routing" in contract_data)
    )


def parse_as_startup(contract_yaml: str) -> ModelDiscoveredContract:
    """Read sent contract text with the parser start-up reads a file with.

    The text is kept on disk under its own digest, because the wiring reads the
    contract file again for state, published events and dead-letter topics.
    """
    from omnibase_infra.runtime.auto_wiring.discovery import _parse_contract

    digest = hashlib.sha256(contract_yaml.encode("utf-8")).hexdigest()
    directory = Path(tempfile.gettempdir()) / "onex-sent-contracts" / digest
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "contract.yaml"
    # Swapped in whole: another process may be reading the same text's file.
    handle, written = tempfile.mkstemp(dir=directory)
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(contract_yaml)
    Path(written).replace(path)
    return _parse_contract(
        contract_path=path,
        entry_point_name="kafka",
        package_name="dynamic",
        package_version="",
    )


def node_contract_descriptor(
    node_name: str,
    contract_data: dict[str, object],
    contract_yaml: str,
    handler_class: str | None,
) -> ModelHandlerDescriptor:
    """Describe a sent node contract for the source's cache."""
    contract = parse_as_startup(contract_yaml)
    kind = contract.node_type.split("_")[0].lower()
    if kind not in get_args(LiteralHandlerKind):
        raise ValueError(f"Invalid node_type value '{contract.node_type}'")
    version = contract.contract_version
    return ModelHandlerDescriptor(
        handler_id=f"node.{node_name}",
        name=contract.name,
        version=ModelSemVer(
            major=version.major, minor=version.minor, patch=version.patch
        ),
        handler_kind=cast("LiteralHandlerKind", kind),
        description=contract.description,
        handler_class=handler_class,
        contract_path=None,
        contract_config=cast(
            "dict[str, JsonType]",
            {**contract_data, SENT_CONTRACT_YAML_KEY: contract_yaml},
        ),
        input_model=_model_path(contract_data.get("input_model")),
        output_model=_model_path(contract_data.get("output_model")),
    )


def _model_path(declared: object) -> str:
    """Render a declared model; the descriptor takes only a dotted path."""
    if isinstance(declared, Mapping):
        declared = f"{declared.get('module')}.{declared.get('name')}"
    if isinstance(declared, str) and _DOTTED_PATH.fullmatch(declared):
        return declared
    return "builtins.object"


def _event_bus_wiring(config: Mapping[str, object]) -> ModelEventBusWiring | None:
    from omnibase_infra.runtime.auto_wiring.models.model_event_bus_wiring import (
        ModelEventBusWiring,
    )

    eb_raw = config.get("event_bus")
    if isinstance(eb_raw, dict):
        return ModelEventBusWiring.model_validate(eb_raw)

    consumed_raw = config.get("yaml_consumed_events")
    published_raw = config.get("yaml_published_events")
    subscribe_topics = (
        tuple(
            str(item.get("event_type"))
            for item in consumed_raw
            if isinstance(item, dict) and item.get("event_type")
        )
        if isinstance(consumed_raw, list)
        else ()
    )
    publish_topics = (
        tuple(
            str(item.get("event_type") or item.get("topic"))
            for item in published_raw
            if isinstance(item, dict) and (item.get("event_type") or item.get("topic"))
        )
        if isinstance(published_raw, list)
        else ()
    )
    if not subscribe_topics and not publish_topics:
        return None
    return ModelEventBusWiring(
        subscribe_topics=subscribe_topics,
        publish_topics=publish_topics,
        consumer_purpose=None,
        plugin_managed=False,
    )


def build_handler_routing(
    config: Mapping[str, object],
) -> ModelHandlerRouting | None:
    """Parse ``handler_routing`` of a cached descriptor as discovery does."""
    from omnibase_infra.runtime.auto_wiring.discovery import _parse_handler_routing

    hr_raw = config.get("handler_routing")
    if not isinstance(hr_raw, dict):
        return None
    return _parse_handler_routing(hr_raw)


def build_materialization_contract(
    node_name: str,
    descriptor: ModelHandlerDescriptor,
    environment: str,
) -> ModelDiscoveredContract:
    """Build the contract the wiring takes from one cached descriptor."""
    from omnibase_core.models.contracts.subcontracts.model_db_ownership_subcontract import (
        ModelDbOwnershipSubcontract,
    )
    from omnibase_infra.runtime.auto_wiring.models import ModelDiscoveredContract
    from omnibase_infra.runtime.auto_wiring.models.model_contract_version import (
        ModelContractVersion,
    )

    config = descriptor.contract_config or {}
    sent = config.get(SENT_CONTRACT_YAML_KEY)
    if isinstance(sent, str):
        return parse_as_startup(sent).model_copy(
            update={"name": node_name, "entry_point_name": f"kafka.{node_name}"}
        )

    ver = descriptor.version
    db_io_raw = config.get("db_io")
    db_io = (
        ModelDbOwnershipSubcontract.model_validate(db_io_raw)
        if db_io_raw is not None
        else None
    )
    event_bus = _event_bus_wiring(config)
    root_terminal_event = config.get("terminal_event")
    terminal_event = (
        root_terminal_event
        if isinstance(root_terminal_event, str)
        else event_bus.terminal_event
        if event_bus is not None
        else None
    )
    return ModelDiscoveredContract(
        name=node_name,
        node_type=descriptor.handler_kind,
        description=descriptor.description or "",
        contract_version=ModelContractVersion(
            major=ver.major,
            minor=ver.minor,
            patch=ver.patch,
        ),
        node_version=str(descriptor.version),
        contract_path=Path(f"/kafka/{environment}/{node_name}/contract.yaml"),
        entry_point_name=f"kafka.{node_name}",
        package_name="dynamic",
        terminal_event=terminal_event,
        event_bus=event_bus,
        handler_routing=build_handler_routing(config),
        db_io=db_io,
    )


def refusal_reason(
    contract: ModelDiscoveredContract,
) -> EnumMaterializationRejection | None:
    """Name why the wiring declined a contract that subscribes nothing."""
    if contract.event_bus is None and contract.db_io is None:
        return None
    if contract.event_bus is None or not contract.event_bus.subscribe_topics:
        return EnumMaterializationRejection.NO_SUBSCRIPTIONS
    return EnumMaterializationRejection.WIRING_FAILED


class WireLedger:
    """What the subscriptions of one first wire have done so far."""

    def __init__(self) -> None:
        self.tasks: list[asyncio.Task[object]] = []
        self.subscriptions: list[tuple[str, object]] = []
        # Every callback of this wire goes through the one gate.
        self.gate = ModelSubscriptionGate()
        self.bus: object | None = None


# Stops still running after their limit, held until they end.
_late_stops: set[asyncio.Task[None]] = set()


_ledger: ContextVar[WireLedger | None] = ContextVar(
    "sent_contract_wire_ledger", default=None
)


async def subscribe_contract_topic(
    bus: ProtocolEventBusSubscriber,
    *,
    event_bus: object,
    topic: str,
    node_identity: ModelNodeIdentity,
    on_message: Callable[..., Awaitable[None]],
    auto_offset_reset: str | None,
    contract_name: str,
) -> None:
    """Subscribe one topic of a contract, noting it for a release."""
    ledger = _ledger.get()
    task = asyncio.current_task()
    if ledger is not None and task is not None:
        ledger.tasks.append(task)
    if ledger is not None:
        ledger.bus = bus
        on_message = ledger.gate.wrap(on_message)
    if auto_offset_reset is None:
        subscription: object = await bus.subscribe(
            topic=topic,
            node_identity=node_identity,
            on_message=on_message,
        )
    else:
        from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka

        if not isinstance(event_bus, EventBusKafka):
            raise TypeError(
                f"contract '{contract_name}' needs auto_offset_reset="
                f"{auto_offset_reset!r} for a demand start, which only the "
                f"Kafka bus supports, not {type(event_bus).__name__} (OMN-18087)"
            )
        subscription = await event_bus.subscribe(
            topic=topic,
            node_identity=node_identity,
            on_message=cast(
                "Callable[[ModelEventMessage], Awaitable[None]]", on_message
            ),
            auto_offset_reset=auto_offset_reset,
        )
    if ledger is not None:
        ledger.subscriptions.append((topic, subscription))


async def _stop_limit_seconds(event_bus: object | None) -> float:
    """How long a release waits for stops: the stored bound, else the bus's own.

    A bus with neither is not waited on. Its callbacks are already off.
    """
    setting = await ModelShutdownDrainSetting.read()
    if setting is not None:
        return setting.drain_seconds
    config = getattr(event_bus, "config", None)
    configured = getattr(config, "consumer_shutdown_drain_seconds", None)
    return configured if isinstance(configured, float) else 0.0


async def _ended_badly(
    waited: Mapping[asyncio.Task[None], str], limit: float
) -> list[tuple[str, str]]:
    """Wait up to the limit; name what did not end well, and how."""
    if waited:
        await asyncio.wait(waited, timeout=limit)
    bad: list[tuple[str, str]] = []
    for future, name in waited.items():
        if not future.done():
            _late_stops.add(future)
            future.add_done_callback(_late_stop_ended)
            bad.append((name, f"still running after {limit}s"))
        elif future.cancelled():
            bad.append((name, "cancelled"))
        elif (error := future.exception()) is not None:
            bad.append((name, sanitize_error_message(cast("Exception", error))))
    return bad


async def _shut_down_started(
    contract_name: str,
    started: list[DispatchTarget],
    event_bus: object | None,
) -> None:
    """Shut down, once each, the effect handlers a failed load had started."""
    stopping = {
        asyncio.ensure_future(cast("Callable[[], Awaitable[None]]", stop)()): (
            type(handler).__name__
        )
        for handler in started
        if callable(stop := getattr(handler, "shutdown", None))
    }
    limit = await _stop_limit_seconds(event_bus)
    for name, outcome in await _ended_badly(stopping, limit):
        logger.error(
            "Handler of sent contract %s not shut down: handler=%s %s",
            contract_name,
            name,
            outcome,
        )


def _late_stop_ended(stopping: asyncio.Task[None]) -> None:
    """Forget a stop that outlived its limit, reading how it ended."""
    _late_stops.discard(stopping)
    if not stopping.cancelled() and stopping.exception() is not None:
        logger.warning("A late subscription stop or handler shutdown raised")


async def _release(
    contract_name: str,
    dispatch_engine: object,
    ledger: WireLedger,
    dispatchers_before: frozenset[str],
    routes_before: frozenset[str],
    unstopped: list[str],
) -> None:
    """Remove every subscription, route and dispatcher this wire added.

    The callbacks are switched off first, so none answers again from here on,
    also when its stop raises, outlives its limit or is cancelled. Every stop
    is then tried: a topic whose stop has not ended well is named in
    ``unstopped``, and a stop past its limit is left running to finish.
    """
    ledger.gate.pause()
    try:
        # One failed subscribe leaves its siblings running; let them finish first.
        pending = [t for t in ledger.tasks if t is not asyncio.current_task()]
        if pending:
            await asyncio.wait(pending)
        limit = await _stop_limit_seconds(ledger.bus)
        stops = {
            asyncio.ensure_future(cast("Callable[[], Awaitable[None]]", stop)()): topic
            for topic, subscription in ledger.subscriptions
            if callable(stop := getattr(subscription, "stop", subscription))
        }
        for topic, outcome in await _ended_badly(stops, limit):
            unstopped.append(topic)
            logger.error(
                "Subscription of sent contract %s switched off but not stopped: "
                "topic=%s %s",
                contract_name,
                topic,
                outcome,
            )
    finally:
        _remove_registrations(
            contract_name, dispatch_engine, dispatchers_before, routes_before
        )


def _remove_registrations(
    contract_name: str,
    dispatch_engine: object,
    dispatchers_before: frozenset[str],
    routes_before: frozenset[str],
) -> None:
    from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

    if not isinstance(dispatch_engine, MessageDispatchEngine):
        return
    with dispatch_engine._registration_lock:
        added = {
            dispatcher_id
            for dispatcher_id, entry in dispatch_engine._dispatchers.items()
            if dispatcher_id not in dispatchers_before
            and entry.owner_contract_name == contract_name
        }
        for route_id, route in list(dispatch_engine._routes.items()):
            if route_id not in routes_before and route.handler_id in added:
                del dispatch_engine._routes[route_id]
        for dispatcher_id in added:
            del dispatch_engine._dispatchers[dispatcher_id]
        for ids in dispatch_engine._dispatchers_by_category.values():
            ids[:] = [item for item in ids if item not in added]
        dispatch_engine._ids_by_owner.get(contract_name, set()).difference_update(added)


async def wire_releasing_on_failure(
    contract_name: str,
    dispatch_engine: object,
    wire: Callable[[], Awaitable[ModelContractWiringResult]],
    unstopped: list[str],
) -> ModelContractWiringResult:
    """Run one first wire; unless it ends wired, take back what it added."""
    from omnibase_infra.runtime.auto_wiring.report import EnumWiringOutcome

    dispatchers_before = frozenset(getattr(dispatch_engine, "_dispatchers", ()))
    routes_before = frozenset(getattr(dispatch_engine, "_routes", ()))
    ledger = WireLedger()
    reset = _ledger.set(ledger)
    wired = False
    try:
        result = await wire()
        wired = result.outcome == EnumWiringOutcome.WIRED
        return result
    finally:
        _ledger.reset(reset)
        if not wired:
            await _release(
                contract_name,
                dispatch_engine,
                ledger,
                dispatchers_before,
                routes_before,
                unstopped,
            )


def reserve_materialization(
    lock: threading.Lock,
    reserved: set[tuple[str, str]],
    pending: set[tuple[str, str]],
    node_name: str,
    canon_hash: str,
) -> ModelDynamicMaterializationResult | tuple[str, str]:
    """Reserve one (node, hash) pair as pending, or say what already holds it."""
    key = (node_name, canon_hash)
    with lock:
        if key in reserved:
            return ModelDynamicMaterializationResult(
                contract_name=node_name,
                contract_hash=canon_hash,
                status=EnumMaterializationStatus.PENDING
                if key in pending
                else EnumMaterializationStatus.ALREADY_MATERIALIZED,
            )
        held = [existing for name, existing in reserved if name == node_name]
        if not held:
            reserved.add(key)
            pending.add(key)
            return key
    logger.warning(
        "Version conflict: node already materialized with different contract_hash",
        extra={
            "node_name": node_name,
            "existing_hash": held[0],
            "incoming_hash": canon_hash,
        },
    )
    return ModelDynamicMaterializationResult(
        contract_name=node_name,
        contract_hash=canon_hash,
        status=EnumMaterializationStatus.REJECTED,
        reason=EnumMaterializationRejection.VERSION_CONFLICT,
    )


async def activate_sent_contract(
    *,
    contract: ModelDiscoveredContract,
    canon_hash: str,
    lock: threading.Lock,
    reserved: set[tuple[str, str]],
    pending: set[tuple[str, str]],
    dispatch_engine: object,
    event_bus: object | None,
    environment: str,
    container: object | None,
    topology: ModelDeploymentTopology | None,
    startup_inputs: StartupWiringInputs | None,
    wire_contract: Callable[..., Awaitable[ModelContractWiringResult]],
) -> ModelDynamicMaterializationResult:
    """Wire one sent contract once, with what start-up wired with.

    The pair is pending until the wire ends. Anything but a wired end, a
    cancellation included, releases it.
    """
    from omnibase_infra.runtime.auto_wiring.report import EnumWiringOutcome

    name = contract.name
    refused = partial(
        ModelDynamicMaterializationResult,
        contract_name=name,
        contract_hash=canon_hash,
        status=EnumMaterializationStatus.REJECTED,
    )
    subscribes = contract.event_bus is not None and contract.event_bus.subscribe_topics
    if event_bus is None and subscribes:
        return refused(
            reason=EnumMaterializationRejection.NO_EVENT_BUS,
            detail="the contract subscribes topics and this runtime has no event bus",
        )
    reservation = reserve_materialization(lock, reserved, pending, name, canon_hash)
    if isinstance(reservation, ModelDynamicMaterializationResult):
        return reservation
    ready = False
    unstopped: list[str] = []
    started: list[DispatchTarget] = []

    async def _wire() -> ModelContractWiringResult:
        inputs = startup_inputs or StartupWiringInputs()
        appliers = await inputs.appliers_for(contract, started)
        return await wire_releasing_on_failure(
            name,
            dispatch_engine,
            partial(
                wire_contract,
                contract=contract,
                dispatch_engine=cast("ProtocolDispatchEngine", dispatch_engine),
                event_bus=event_bus,
                environment=environment,
                container=container,
                topology=topology,
                result_appliers_by_contract=appliers,
                materialized_explicit_dependencies=inputs.explicit_dependencies,
                dynamic_materialization_authorized=True,
            ),
            unstopped,
        )

    try:
        # The wiring boundary: a raised wire is an answer, a cancellation is not.
        (result,) = await asyncio.gather(_wire(), return_exceptions=True)
        reason: EnumMaterializationRejection | None
        if isinstance(result, BaseException):
            if not isinstance(result, Exception):
                raise result
            reason = EnumMaterializationRejection.WIRING_FAILED
            detail = f"{type(result).__name__}: {sanitize_error_message(result)}"
        elif result.outcome == EnumWiringOutcome.WIRED:
            ready = True
            logger.info(
                "Contract materialized into live dispatch engine",
                extra={
                    "node_name": name,
                    "dispatchers": result.dispatchers_registered,
                    "topics": result.topics_subscribed,
                },
            )
            return ModelDynamicMaterializationResult(
                contract_name=name,
                contract_hash=canon_hash,
                subscribed_topics=result.topics_subscribed,
                registered_handlers=result.dispatchers_registered,
                materialization_correlation_id=uuid4(),
                status=EnumMaterializationStatus.MATERIALIZED,
            )
        else:
            reason = refusal_reason(contract)
            detail = result.reason
    finally:
        try:
            if not ready and started:
                await _shut_down_started(name, started, event_bus)
        finally:
            with lock:
                pending.discard(reservation)
                if not ready:
                    reserved.discard(reservation)
    if unstopped:
        detail += (
            f"; subscriptions switched off but not stopped: {', '.join(unstopped)}"
        )
    logger.warning(
        "Contract materialization refused: node=%s detail=%s",
        name,
        detail,
        extra={"node_name": name, "detail": detail},
    )
    return refused(reason=reason, detail=detail)


async def materialize_through_startup_wiring(
    *,
    node_name: str,
    contract_config: Mapping[str, object],
    source: KafkaContractSource | None,
    dispatch_engine: object,
    event_bus: object | None,
    container: object | None,
    topology: ModelDeploymentTopology | None,
    startup_inputs: StartupWiringInputs | None,
    correlation_id: UUID,
) -> bool:
    """Hand one cached contract to the source's start-up wiring.

    Start-up wires only the contracts this runtime's profile owns, so a sent
    contract of another profile is refused by name.
    """
    from omnibase_infra.runtime.auto_wiring.profile_ownership import (
        runtime_profile_owns_contract,
    )

    # The node selection lists what boots at start-up; a sent contract is an
    # explicit request, so only its profile and lane ownership are judged.
    unselected = {
        key: value
        for key, value in os.environ.items()
        if key != ENV_RUNTIME_NODE_SELECTION
    }
    if not runtime_profile_owns_contract(
        contract_config, resolve_runtime_profile_name(), environ=unselected
    ):
        refused = EnumMaterializationRejection.PROFILE_MISMATCH
        logger.warning(
            "Sent contract materialization rejected: node=%s reason=%s",
            node_name,
            refused.value,
            extra={"node_name": node_name, "correlation_id": str(correlation_id)},
        )
        return False
    if source is None or dispatch_engine is None:
        logger.warning(
            "Cannot materialize sent contract without Kafka source and dispatch engine",
            extra={"node_name": node_name, "correlation_id": str(correlation_id)},
        )
        return False
    materialization = await source.materialize_cached_contract(
        node_name=node_name,
        dispatch_engine=dispatch_engine,
        event_bus=event_bus,
        environment=source.environment,
        container=container,
        topology=topology,
        startup_inputs=startup_inputs,
    )
    accepted = materialization.status in {
        EnumMaterializationStatus.MATERIALIZED,
        EnumMaterializationStatus.ALREADY_MATERIALIZED,
    }
    if not accepted:
        reason = materialization.reason
        logger.warning(
            "Sent contract materialization rejected: node=%s status=%s reason=%s %s",
            node_name,
            materialization.status.value,
            reason.value if reason is not None else None,
            materialization.detail,
            extra={
                "node_name": node_name,
                "status": materialization.status.value,
                "reason": reason.value if reason is not None else None,
                "correlation_id": str(correlation_id),
            },
        )
    return accepted
