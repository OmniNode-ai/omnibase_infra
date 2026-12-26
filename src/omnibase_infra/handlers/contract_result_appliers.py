# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Build the result appliers of a contract, at start-up and when sent (OMN-28534).

The kernel derives the appliers of its boot manifest here and hands the same
objects, with its constructor dependencies, to the runtime host, so a contract
sent over the bus is wired with what start-up used.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol
from uuid import UUID

from omnibase_infra.errors import RuntimeHostError

if TYPE_CHECKING:
    from omnibase_core.models.container.model_onex_container import (
        ModelONEXContainer,
    )
    from omnibase_core.models.dispatch.model_handler_ref import ModelHandlerRef
    from omnibase_infra.protocols import (
        ProtocolDispatchResultApplier,
        ProtocolEventBusLike,
    )
    from omnibase_infra.runtime.auto_wiring.models import ModelDiscoveredContract

logger = logging.getLogger(__name__)


class ProtocolIntentEffectHandler(Protocol):
    """An effect handler an intent is delivered to."""

    async def handle(self, envelope: object) -> object: ...

    async def initialize(self, config: dict[str, object]) -> None: ...


@dataclass(frozen=True)
class ResultApplierDerivation:
    """What deriving an applier from a contract needs from the composition root."""

    event_bus: ProtocolEventBusLike
    container: ModelONEXContainer
    database_dsn: str
    output_topic: str
    correlation_id: UUID
    is_raw_event_projection: Callable[[ModelDiscoveredContract], bool]
    build_effect_handler: Callable[[ModelHandlerRef], ProtocolIntentEffectHandler]

    def from_published_events(
        self,
        contracts: Iterable[ModelDiscoveredContract],
        appliers: dict[str, ProtocolDispatchResultApplier],
        placeholders: set[str],
    ) -> None:
        """Register an applier for each contract that declares published events.

        A purpose-built registration takes precedence; a name in
        ``placeholders`` is a pre-manifest fallback and is upgraded in place.
        """
        from omnibase_infra.runtime.event_bus_subcontract_wiring import (
            load_published_events_map,
        )
        from omnibase_infra.runtime.service_dispatch_result_applier import (
            build_contract_result_applier,
        )

        for contract in contracts:
            if contract.name in appliers and contract.name not in placeholders:
                continue
            if contract.event_bus is None or not contract.event_bus.publish_topics:
                continue
            published = load_published_events_map(Path(contract.contract_path), logger)
            if not published:
                continue
            topics = tuple(contract.event_bus.publish_topics)
            upgraded = contract.name in placeholders
            # OMN-15468: the ONE contract-derived factory carries both the
            # published_events map and the declared failure terminal.
            appliers[contract.name] = build_contract_result_applier(
                event_bus=self.event_bus,
                contract_path=Path(contract.contract_path),
                publish_topics=topics,
                output_topic=topics[0],
                output_topic_map=published,
                allowed_output_topics=topics,
            )
            placeholders.discard(contract.name)
            logger.info(
                "Auto-wiring result applier %s from published_events "
                "(contract=%s, node_type=%s, topics=%s, correlation_id=%s)",
                "UPGRADED from pre-manifest fallback" if upgraded else "registered",
                contract.name,
                contract.node_type,
                topics,
                self.correlation_id,
            )

    async def from_intent_routing(
        self,
        contracts: Iterable[ModelDiscoveredContract],
        appliers: dict[str, ProtocolDispatchResultApplier],
        effect_contracts: Iterable[ModelDiscoveredContract],
        started: list[ProtocolIntentEffectHandler] | None = None,
    ) -> None:
        """Derive appliers for audit/projection consumers that emit intents.

        OMN-14516: each ``intent_type -> effect_node`` entry of a consumer's
        ``intent_consumption.intent_routing_table`` resolves to the effect
        node's own handler. ``effect_contracts`` is the FULL discovery set,
        because the effect may be owned by another runtime profile (OMN-14517).
        A consumer left without an applier FAILS wiring (fail-closed).
        """
        from omnibase_infra.runtime.intent_effects import IntentEffectDispatchBridge
        from omnibase_infra.runtime.service_dispatch_result_applier import (
            build_static_result_applier,
        )
        from omnibase_infra.runtime.service_intent_executor import IntentExecutor
        from omnibase_infra.runtime.service_intent_routing_loader import (
            load_intent_routing_table,
        )

        if not self.database_dsn:
            logger.warning(
                "OMNIBASE_INFRA_DB_URL is not set — audit/projection result "
                "appliers cannot be derived; any consumer declaring an "
                "intent_routing_table will FAIL wiring (fail-closed) "
                "(correlation_id=%s)",
                self.correlation_id,
            )
            return
        by_name = {c.name: c for c in effect_contracts}
        for contract in contracts:
            if contract.name in appliers:
                continue
            if not self.is_raw_event_projection(contract):
                continue
            routing = load_intent_routing_table(
                Path(contract.contract_path), logger_override=logger
            )
            if not routing:
                continue
            executor = IntentExecutor(container=self.container)
            for intent_type, effect_node in routing.items():
                effect = by_name.get(effect_node)
                if effect is None or effect.handler_routing is None:
                    raise RuntimeHostError(
                        f"intent_routing_table on {contract.name!r} routes "
                        f"{intent_type!r} to effect node {effect_node!r}, which "
                        f"is absent from the manifest or declares no "
                        f"handler_routing — cannot derive its result applier."
                    )
                entries = effect.handler_routing.handlers
                ref = next(
                    (e.handler for e in entries if e.operation == intent_type), None
                )
                if ref is None and len(entries) == 1:
                    ref = entries[0].handler
                if ref is None:
                    raise RuntimeHostError(
                        f"effect node {effect_node!r} exposes no handler whose "
                        f"operation matches intent_type {intent_type!r} (declared "
                        f"by {contract.name!r}) — cannot derive applier."
                    )
                effect_handler = self.build_effect_handler(ref)
                await effect_handler.initialize({})
                if started is not None:
                    started.append(effect_handler)
                executor.register_handler(
                    intent_type, IntentEffectDispatchBridge(effect_handler)
                )
            # OMN-15468: the applier delivers intents to a durable write effect;
            # there is no failure terminal to re-route a verdict to.
            appliers[contract.name] = build_static_result_applier(
                event_bus=self.event_bus,
                output_topic=self.output_topic,
                intent_executor=executor,
                failure_terminal_topics=(),
            )
            logger.info(
                "Derived result applier for audit/projection consumer "
                "(contract=%s, intents=%s, correlation_id=%s)",
                contract.name,
                sorted(routing),
                self.correlation_id,
            )


@dataclass(frozen=True)
class StartupWiringInputs:
    """The objects start-up wired with, held for the contracts sent later."""

    result_appliers: dict[str, ProtocolDispatchResultApplier] = field(
        default_factory=dict
    )
    explicit_dependencies: dict[str, dict[str, object]] | None = None
    derivation: ResultApplierDerivation | None = None
    placeholders: frozenset[str] = frozenset()
    effect_contracts: tuple[ModelDiscoveredContract, ...] = ()

    async def appliers_for(
        self,
        contract: ModelDiscoveredContract,
        started: list[ProtocolIntentEffectHandler] | None = None,
    ) -> dict[str, ProtocolDispatchResultApplier]:
        """Return start-up's appliers, with the one a sent contract derives."""
        appliers = dict(self.result_appliers)
        if self.derivation is None:
            return appliers
        placeholders = set(self.placeholders)
        self.derivation.from_published_events((contract,), appliers, placeholders)
        await self.derivation.from_intent_routing(
            (contract,), appliers, (*self.effect_contracts, contract), started
        )
        return appliers
