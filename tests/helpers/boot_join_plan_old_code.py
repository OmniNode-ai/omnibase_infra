# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The old code as a boot join decision (OMN-28646).

Turns a ``ModelBootJoinRequest`` into the manifest, wiring report and demand
source that ``subscribe_wired_contract_topics`` reads, runs it, and reads the
join order and the exclusions back. Topic readings are classified by the old
code's own ``split_in_use``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Sequence
from unittest.mock import MagicMock, patch

from omnibase_infra.enums import EnumConsumerGroupPurpose
from omnibase_infra.event_bus.model_contract_attach_exclusion import (
    ModelContractAttachExclusion,
)
from omnibase_infra.event_bus.model_topic_readiness_config import (
    ModelTopicReadinessConfig,
)
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.handlers.kafka_demand_measure import split_in_use
from omnibase_infra.models import ModelNodeIdentity
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    subscribe_wired_contract_topics,
    wire_from_manifest,
)
from omnibase_infra.runtime.auto_wiring.models import (
    ModelAutoWiringManifest,
    ModelDiscoveredContract,
)
from omnibase_infra.runtime.auto_wiring.report import (
    EnumWiringOutcome,
    ModelContractWiringResult,
)
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine
from tests.helpers.boot_join_plan_checks import (
    EnumBootDemandPolicy,
    EnumBootTopicReading,
    ModelBootContractFacts,
    ModelBootExclusion,
    ModelBootJoinPlan,
    ModelBootJoinRequest,
    ModelBootTopicReading,
)
from tests.unit.runtime.auto_wiring.test_omn18087_boot_subscribes_only_topics_in_use import (
    RecordingKafkaBus,
)
from tests.unit.runtime.auto_wiring.test_per_contract_boot_interleave import (
    RecordingProvisioner,
    _contract,
    _fake_handler_cls,
)


class _ReadingsDemandSource:
    """A demand source that answers from the request's topic readings."""

    def __init__(self, readings: tuple[ModelBootTopicReading, ...]) -> None:
        self._readings = readings

    async def watch_idle_topics(
        self,
        topics: Collection[str],
        on_first_record: Callable[[str], Awaitable[None]],
        *,
        watch_retained: Collection[str] = (),
    ) -> tuple[frozenset[str], Callable[[], Awaitable[None]]]:
        by_topic = {r.topic: r.reading for r in self._readings}
        # A topic the request gives no reading for is a mistake in the case.
        read = {topic: by_topic[topic] for topic in topics}
        in_use, _watched = split_in_use(
            {topic: topic for topic in topics},
            {t for t, r in read.items() if r is EnumBootTopicReading.RETAINED},
            {t for t, r in read.items() if r is not EnumBootTopicReading.UNREADABLE},
            watch_retained,
            (),
        )

        async def stop() -> None:
            return None

        return in_use, stop


def _as_declared(
    contract: ModelDiscoveredContract, facts: ModelBootContractFacts
) -> ModelDiscoveredContract:
    assert contract.event_bus is not None
    event_bus = contract.event_bus.model_copy(
        update={
            "plugin_managed": facts.plugin_managed,
            "consumer_purpose": "projection" if facts.raw_projection else None,
        }
    )
    return contract.model_copy(update={"event_bus": event_bus})


def _as_reported(
    result: ModelContractWiringResult, facts: ModelBootContractFacts
) -> ModelContractWiringResult:
    update: dict[str, object] = {}
    if not facts.wired:
        update["outcome"] = EnumWiringOutcome.SKIPPED
    if not facts.has_dispatcher:
        update["dispatchers_registered"] = ()
    if facts.all_dispatchers_noop:
        update["nonwriting_handlers"] = ("FakeHandler",) * len(result.wirings)
    return result.model_copy(update=update)


class _OwnerRecordingBus(RecordingKafkaBus):
    """Also records which contract each join is for, so a topic may be shared."""

    def __init__(self) -> None:
        super().__init__()
        self.owners: list[tuple[str, str]] = []

    async def subscribe(
        self,
        topic: str,
        node_identity: ModelNodeIdentity | None = None,
        on_message: Callable[[ModelEventMessage], Awaitable[None]] | None = None,
        *,
        group_id: str | None = None,
        purpose: EnumConsumerGroupPurpose = EnumConsumerGroupPurpose.CONSUME,
        required_for_readiness: bool = False,
        auto_offset_reset: str | None = None,
    ) -> Callable[[], Awaitable[None]]:
        assert node_identity is not None
        self.owners.append((node_identity.node_name, topic))
        return await super().subscribe(
            topic,
            node_identity,
            on_message,
            group_id=group_id,
            purpose=purpose,
            required_for_readiness=required_for_readiness,
            auto_offset_reset=auto_offset_reset,
        )


def join_order_of(joins: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    """Contracts in first-join order; a repeated (contract, topic) join stays visible."""
    seen: set[tuple[str, str]] = set()
    order: list[str] = []
    for name, topic in joins:
        if name not in order or (name, topic) in seen:
            order.append(name)
        seen.add((name, topic))
    return tuple(order)


async def decide_with_old_code(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
    """The answer the old code gives for *request*."""
    plain = tuple(_contract(c.name, c.subscribe_topics) for c in request.contracts)
    facts = {c.name: c for c in request.contracts}
    engine = MessageDispatchEngine()
    bus = _OwnerRecordingBus()
    with patch(
        "omnibase_infra.runtime.auto_wiring.handler_wiring._import_handler_class",
        return_value=_fake_handler_cls(),
    ):
        # The report lists every contract; the live engine holds dispatchers only
        # for the contracts that have one, which the old code verifies.
        report = await wire_from_manifest(
            ModelAutoWiringManifest(contracts=plain),
            MessageDispatchEngine(),
            event_bus=bus,
            environment="local",
            subscribe_immediately=False,
        )
        await wire_from_manifest(
            ModelAutoWiringManifest(
                contracts=tuple(c for c in plain if facts[c.name].has_dispatcher)
            ),
            engine,
            event_bus=bus,
            environment="local",
            subscribe_immediately=False,
        )
        engine.freeze()
        manifest = ModelAutoWiringManifest(
            contracts=tuple(
                _as_declared(contract, facts[contract.name])
                for contract in plain
                if facts[contract.name].in_manifest
            )
        )
        report = report.model_copy(
            update={
                "results": tuple(
                    _as_reported(result, facts[result.contract_name])
                    for result in report.results
                    if facts[result.contract_name].in_report
                )
            }
        )
        exclusions: list[ModelContractAttachExclusion] = []
        await subscribe_wired_contract_topics(
            manifest=manifest,
            report=report,
            dispatch_engine=engine,
            event_bus=bus,
            environment="local",
            result_appliers_by_contract={
                c.name: MagicMock() for c in request.contracts if c.has_result_applier
            },
            provisioner=RecordingProvisioner(),
            readiness_config=ModelTopicReadinessConfig(
                max_concurrent_contract_attach=1,
                priority_contracts=request.priority_contracts,
            ),
            exclusions_out=exclusions,
            demand_source=None
            if request.policy is EnumBootDemandPolicy.ALL
            else _ReadingsDemandSource(request.topic_readings),
            demand_watch_stops_out=[],
            defer_retained=request.policy is EnumBootDemandPolicy.GATE_REQUIRED,
        )
    return ModelBootJoinPlan(
        join_order=join_order_of(bus.owners),
        excluded=tuple(
            ModelBootExclusion(contract_name=e.contract_name, reason=e.reason)
            for e in exclusions
        ),
    )
