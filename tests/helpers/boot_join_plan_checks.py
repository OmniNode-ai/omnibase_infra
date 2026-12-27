# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Which contracts join at boot, written down as checks (OMN-28646).

``BootJoinPlanChecks`` takes the decision under test as a parameter. Today it is
the old code (``tests/helpers/boot_join_plan_old_code.py``); the node that
replaces it is put behind the same checks. Each ``check_*`` method names its
source in its docstring: a requirement (ticket and criterion) or the old code.

The position rules of OMN-28570 AC1 to AC3 (records that arrived while a node
was down) are not written down here; the old code does not give them and they
belong to OMN-28649.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from enum import StrEnum

import pytest
from pydantic import BaseModel, ConfigDict, Field, model_validator

from omnibase_core.models.errors import ModelOnexError
from omnibase_infra.event_bus.enum_contract_attach_exclusion_reason import (
    EnumContractAttachExclusionReason,
)


class EnumBootTopicReading(StrEnum):
    """What start-up read on one subscribe topic."""

    RETAINED = "retained"
    EMPTY = "empty"
    UNREADABLE = "unreadable"


class EnumBootDemandPolicy(StrEnum):
    """The declared boot subscription policy."""

    ALL = "all"
    IN_USE = "in_use"
    GATE_REQUIRED = "gate_required"


class ModelBootContractFacts(BaseModel):
    """What the decision knows about one contract. Defaults describe a joiner."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    subscribe_topics: tuple[str, ...]
    in_manifest: bool = True
    wired: bool = True
    has_dispatcher: bool = True
    raw_projection: bool = False
    has_result_applier: bool = False
    plugin_managed: bool = False
    all_dispatchers_noop: bool = False


class ModelBootTopicReading(BaseModel):
    """The reading of one topic."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    topic: str
    reading: EnumBootTopicReading


class ModelBootJoinRequest(BaseModel):
    """Everything the decision is given. A doubled key is refused."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contracts: tuple[ModelBootContractFacts, ...]
    topic_readings: tuple[ModelBootTopicReading, ...] = Field(default=())
    priority_contracts: tuple[str, ...] = Field(default=())
    policy: EnumBootDemandPolicy = EnumBootDemandPolicy.ALL

    @model_validator(mode="after")
    def _refuse_doubled_keys(self) -> ModelBootJoinRequest:
        keys = {
            "contract": [c.name for c in self.contracts],
            "topic reading": [r.topic for r in self.topic_readings],
            "priority contract": list(self.priority_contracts),
        }
        for kind, names in keys.items():
            doubled = sorted({n for n in names if names.count(n) > 1})
            if doubled:
                raise ValueError(f"doubled {kind}: {doubled}")
        return self


class ModelBootExclusion(BaseModel):
    """One contract that does not join at boot, and why."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_name: str
    reason: EnumContractAttachExclusionReason


class ModelBootJoinPlan(BaseModel):
    """The answer: who joins, in join order, and who is excluded."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    join_order: tuple[str, ...]
    excluded: tuple[ModelBootExclusion, ...]


type BootJoinDecision = Callable[[ModelBootJoinRequest], Awaitable[ModelBootJoinPlan]]


def contract_facts(name: str, **overrides: bool) -> ModelBootContractFacts:
    """A contract on its own command topic ``onex.cmd.test.<name>.v1``."""
    return ModelBootContractFacts(
        name=name, subscribe_topics=(f"onex.cmd.test.{name}.v1",), **overrides
    )


def event_contract_facts(name: str) -> ModelBootContractFacts:
    """A contract that subscribes no command topic: ``onex.evt.test.<name>.v1``."""
    return ModelBootContractFacts(
        name=name, subscribe_topics=(f"onex.evt.test.{name}.v1",)
    )


def readings_for(
    contract: ModelBootContractFacts, reading: EnumBootTopicReading
) -> tuple[ModelBootTopicReading, ...]:
    """The same *reading* on every topic of *contract*."""
    return tuple(
        ModelBootTopicReading(topic=topic, reading=reading)
        for topic in contract.subscribe_topics
    )


def reason_of(
    plan: ModelBootJoinPlan, name: str
) -> EnumContractAttachExclusionReason | None:
    """The reason *name* was excluded, or None when it was not excluded."""
    for exclusion in plan.excluded:
        if exclusion.contract_name == name:
            return exclusion.reason
    return None


class BootJoinPlanChecks:
    """The shared checks. ``decide`` is the decision under test."""

    def __init__(self, decide: BootJoinDecision) -> None:
        self.decide = decide

    async def check_every_contract_gets_exactly_one_outcome(self) -> None:
        """Requirement OMN-18087 AC6: every contract is attempted at boot or reported excluded, exactly once."""
        joins = contract_facts("joins")
        unwired = contract_facts("unwired", wired=False)
        plugin = contract_facts("plugin", plugin_managed=True)
        idle = contract_facts("idle")
        contracts = (joins, unwired, plugin, idle)
        request = ModelBootJoinRequest(
            contracts=contracts,
            topic_readings=(
                readings_for(joins, EnumBootTopicReading.RETAINED)
                + readings_for(unwired, EnumBootTopicReading.RETAINED)
                + readings_for(plugin, EnumBootTopicReading.RETAINED)
                + readings_for(idle, EnumBootTopicReading.EMPTY)
            ),
            policy=EnumBootDemandPolicy.IN_USE,
        )
        plan = await self.decide(request)
        outcomes = list(plan.join_order) + [e.contract_name for e in plan.excluded]
        assert sorted(outcomes) == sorted(c.name for c in contracts), (
            f"outcomes: {outcomes}"
        )

    async def check_each_exclusion_reason_is_given(self) -> None:
        """Old code subscribe_wired_contract_topics filters; reasons per OMN-17372, OMN-15474, OMN-10864, OMN-17562."""
        request = ModelBootJoinRequest(
            contracts=(
                contract_facts("joins"),
                contract_facts("unwired", wired=False),
                contract_facts("no_dispatcher", has_dispatcher=False),
                contract_facts("raw", raw_projection=True),
                contract_facts("plugin", plugin_managed=True),
                contract_facts("noop", all_dispatchers_noop=True),
            ),
            policy=EnumBootDemandPolicy.ALL,
        )
        plan = await self.decide(request)
        expected = (
            ("unwired", EnumContractAttachExclusionReason.NOT_WIRED),
            (
                "no_dispatcher",
                EnumContractAttachExclusionReason.NO_DISPATCHERS_REGISTERED,
            ),
            (
                "raw",
                EnumContractAttachExclusionReason.RAW_EVENT_PROJECTION_WITHOUT_APPLIER,
            ),
            ("plugin", EnumContractAttachExclusionReason.PLUGIN_MANAGED),
            ("noop", EnumContractAttachExclusionReason.NO_LIVE_DISPATCHER),
        )
        for name, reason in expected:
            assert reason_of(plan, name) is reason, name
        assert reason_of(plan, "joins") is None
        assert plan.join_order == ("joins",)

    async def check_reasons_are_given_in_their_order(self) -> None:
        """Old code: the first filter that matches gives the reason: not wired, no dispatchers, raw projection without applier, plugin managed, no live dispatcher."""
        filters: tuple[
            tuple[dict[str, bool], EnumContractAttachExclusionReason], ...
        ] = (
            ({"wired": False}, EnumContractAttachExclusionReason.NOT_WIRED),
            (
                {"has_dispatcher": False},
                EnumContractAttachExclusionReason.NO_DISPATCHERS_REGISTERED,
            ),
            (
                {"raw_projection": True},
                EnumContractAttachExclusionReason.RAW_EVENT_PROJECTION_WITHOUT_APPLIER,
            ),
            (
                {"plugin_managed": True},
                EnumContractAttachExclusionReason.PLUGIN_MANAGED,
            ),
            (
                {"all_dispatchers_noop": True},
                EnumContractAttachExclusionReason.NO_LIVE_DISPATCHER,
            ),
        )
        contracts: list[ModelBootContractFacts] = []
        expected: list[tuple[str, EnumContractAttachExclusionReason]] = []
        for i in range(len(filters)):
            for j in range(i + 1, len(filters)):
                name = f"pair_{i}_{j}"
                contracts.append(
                    contract_facts(name, **{**filters[i][0], **filters[j][0]})
                )
                expected.append((name, filters[i][1]))
        plan = await self.decide(
            ModelBootJoinRequest(
                contracts=tuple(contracts),
                policy=EnumBootDemandPolicy.ALL,
            )
        )
        for name, reason in expected:
            assert reason_of(plan, name) is reason, f"{name}: expected {reason}"

    async def check_manifest_report_mismatch_is_refused(self) -> None:
        """Old code (OMN-15621): a report naming a contract the manifest lacks is refused before any reason is given."""
        request = ModelBootJoinRequest(
            contracts=(
                contract_facts("joins"),
                contract_facts("ghost", in_manifest=False),
            ),
            policy=EnumBootDemandPolicy.ALL,
        )
        with pytest.raises(ModelOnexError):
            await self.decide(request)

    async def check_priority_contracts_join_first_in_declared_order(self) -> None:
        """Requirement OMN-18087 AC9: priority contracts subscribe before every other contract; old code keeps the declared list order."""
        plan = await self.decide(
            ModelBootJoinRequest(
                contracts=(
                    contract_facts("other_a"),
                    contract_facts("other_b"),
                    contract_facts("second"),
                    contract_facts("first"),
                ),
                priority_contracts=("first", "second"),
                policy=EnumBootDemandPolicy.ALL,
            )
        )
        assert plan.join_order == ("first", "second", "other_a", "other_b")

    async def check_applier_contracts_join_before_the_backlog(self) -> None:
        """Old code _prioritize_subscription_results: after the priority list, contracts with a result applier come before the rest; order inside each rank is kept."""
        plan = await self.decide(
            ModelBootJoinRequest(
                contracts=(
                    contract_facts("plain_a"),
                    contract_facts("applier_a", has_result_applier=True),
                    contract_facts("plain_b"),
                    contract_facts("applier_b", has_result_applier=True),
                    contract_facts("listed"),
                ),
                priority_contracts=("listed",),
                policy=EnumBootDemandPolicy.ALL,
            )
        )
        assert plan.join_order == (
            "listed",
            "applier_a",
            "applier_b",
            "plain_a",
            "plain_b",
        )

    async def check_priority_contract_joins_on_an_empty_topic(self) -> None:
        """Old code split_boot_set_by_demand (OMN-19998, commit 51ca02386): a priority contract joins at boot without waiting for a record."""
        for policy in (EnumBootDemandPolicy.IN_USE, EnumBootDemandPolicy.GATE_REQUIRED):
            listed = contract_facts("listed")
            idle = contract_facts("idle")
            request = ModelBootJoinRequest(
                contracts=(listed, idle),
                topic_readings=readings_for(listed, EnumBootTopicReading.EMPTY)
                + readings_for(idle, EnumBootTopicReading.EMPTY),
                priority_contracts=("listed",),
                policy=policy,
            )
            plan = await self.decide(request)
            assert plan.join_order == ("listed",), (
                f"priority contract should join under policy {policy}"
            )
            assert (
                reason_of(plan, "idle")
                is EnumContractAttachExclusionReason.DEMAND_DEFERRED
            ), f"idle contract should be demand-deferred under policy {policy}"

    async def check_priority_does_not_override_an_exclusion(self) -> None:
        """Old code: the priority list orders and keeps demand-idle contracts; it overrides none of the structural exclusion reasons."""
        contracts = (
            contract_facts("unwired", wired=False),
            contract_facts("plugin", plugin_managed=True),
            contract_facts("noop", all_dispatchers_noop=True),
        )
        plan = await self.decide(
            ModelBootJoinRequest(
                contracts=contracts,
                priority_contracts=("unwired", "plugin", "noop"),
                policy=EnumBootDemandPolicy.ALL,
            )
        )
        assert plan.join_order == ()
        assert reason_of(plan, "unwired") == EnumContractAttachExclusionReason.NOT_WIRED
        assert (
            reason_of(plan, "plugin")
            == EnumContractAttachExclusionReason.PLUGIN_MANAGED
        )
        assert (
            reason_of(plan, "noop")
            == EnumContractAttachExclusionReason.NO_LIVE_DISPATCHER
        )

    async def check_idle_topics_are_deferred(self) -> None:
        """Requirement OMN-18087 AC2: with a demand source, a contract whose subscribe topics hold no record is not joined at boot and is reported DEMAND_DEFERRED."""
        used = contract_facts("used")
        idle = contract_facts("idle")
        request = ModelBootJoinRequest(
            contracts=(used, idle),
            topic_readings=readings_for(used, EnumBootTopicReading.RETAINED)
            + readings_for(idle, EnumBootTopicReading.EMPTY),
            policy=EnumBootDemandPolicy.IN_USE,
        )
        plan = await self.decide(request)
        assert plan.join_order == ("used",)
        assert (
            reason_of(plan, "idle") is EnumContractAttachExclusionReason.DEMAND_DEFERRED
        )

    async def check_unreadable_topic_joins_at_boot(self) -> None:
        """Requirements OMN-18087 AC5 and OMN-25856 AC4: a topic that cannot be read is kept on the boot path."""
        contracts = (
            contract_facts("unreadable"),
            event_contract_facts("unreadable_event"),
        )
        topic_readings = tuple(
            reading
            for contract in contracts
            for reading in readings_for(contract, EnumBootTopicReading.UNREADABLE)
        )
        for policy in (EnumBootDemandPolicy.IN_USE, EnumBootDemandPolicy.GATE_REQUIRED):
            request = ModelBootJoinRequest(
                contracts=contracts, topic_readings=topic_readings, policy=policy
            )
            plan = await self.decide(request)
            assert (
                sorted(plan.join_order)
                == [
                    "unreadable",
                    "unreadable_event",
                ]
                and plan.excluded == ()
            ), f"unreadable topics must join at boot under {policy}"

    async def check_gate_required_defers_a_retained_event_contract(self) -> None:
        """Requirement OMN-25856 AC4: under gate_required a contract on a retained non-command topic is not joined at boot and a command contract in use is."""
        command = contract_facts("command")
        event = event_contract_facts("event")
        topic_readings = readings_for(
            command, EnumBootTopicReading.RETAINED
        ) + readings_for(event, EnumBootTopicReading.RETAINED)
        plan = await self.decide(
            ModelBootJoinRequest(
                contracts=(command, event),
                topic_readings=topic_readings,
                policy=EnumBootDemandPolicy.GATE_REQUIRED,
            )
        )
        assert plan.join_order == ("command",)
        assert (
            reason_of(plan, "event")
            is EnumContractAttachExclusionReason.DEMAND_DEFERRED
        )
        plan = await self.decide(
            ModelBootJoinRequest(
                contracts=(command, event),
                topic_readings=topic_readings,
                policy=EnumBootDemandPolicy.IN_USE,
            )
        )
        assert sorted(plan.join_order) == ["command", "event"]

    async def check_without_demand_every_eligible_contract_joins(self) -> None:
        """Old code: without a demand source (policy all) every eligible contract joins, whatever its topics hold."""
        idle = contract_facts("idle")
        used = contract_facts("used")
        plan = await self.decide(
            ModelBootJoinRequest(
                contracts=(idle, used),
                topic_readings=readings_for(idle, EnumBootTopicReading.EMPTY)
                + readings_for(used, EnumBootTopicReading.RETAINED),
                policy=EnumBootDemandPolicy.ALL,
            )
        )
        assert sorted(plan.join_order) == ["idle", "used"]
        assert plan.excluded == ()

    async def check_the_same_input_gives_the_same_answer(self) -> None:
        """Requirement OMN-28646 AC1: the same input gives the same answer."""
        contracts = (
            contract_facts("a"),
            contract_facts("b"),
            contract_facts("c"),
            contract_facts("d", plugin_managed=True),
        )
        request = ModelBootJoinRequest(
            contracts=contracts,
            topic_readings=(
                *readings_for(contracts[0], EnumBootTopicReading.RETAINED),
                *readings_for(contracts[1], EnumBootTopicReading.EMPTY),
                *readings_for(contracts[2], EnumBootTopicReading.UNREADABLE),
                *readings_for(contracts[3], EnumBootTopicReading.RETAINED),
            ),
            priority_contracts=("c",),
            policy=EnumBootDemandPolicy.IN_USE,
        )
        first = await self.decide(request)
        second = await self.decide(request)
        third = await self.decide(request)
        assert first == second == third
