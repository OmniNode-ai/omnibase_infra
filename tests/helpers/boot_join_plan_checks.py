# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Which contracts join at boot, written down as checks (OMN-28646).

``BootJoinPlanChecks`` takes the decision under test as a parameter. Today it is
the old code (``tests/helpers/boot_join_plan_old_code.py``); the node that
replaces it is put behind the same checks. Each ``check_*`` method names its
source in its docstring: a requirement (ticket and criterion) or the old code.

``BootJoinDifferenceChecks`` holds the named differences: the position rules of
OMN-28570 AC1 to AC3, which the old code does not give. They are red on the old
code, green on the independent reference in the test module and owed by the node
of OMN-28649.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from enum import StrEnum
from typing import Any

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


class EnumBootPartitionState(StrEnum):
    """What start-up read for one group on one partition."""

    READ = "read"
    NEVER_STORED = "never_stored"
    EXPIRED = "expired"
    BEYOND_END = "beyond_end"
    UNREADABLE = "unreadable"


class EnumBootPositionReason(StrEnum):
    """What a consumer position says about one contract."""

    BEHIND = "behind"
    CAUGHT_UP = "caught_up"
    NEVER_STORED = "never_stored"
    EXPIRED = "expired"
    BEYOND_END = "beyond_end"
    UNREADABLE = "unreadable"


class ModelBootContractFacts(BaseModel):
    """What the decision knows about one contract. Defaults describe a joiner."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    subscribe_topics: tuple[str, ...]
    in_manifest: bool = True
    in_report: bool = True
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


class ModelBootPartitionPosition(BaseModel):
    """The position of one contract's own consumer group on one partition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_name: str
    topic: str
    partition: int
    state: EnumBootPartitionState
    committed: int | None = None
    oldest: int = 0
    end: int = 0


class ModelBootJoinRequest(BaseModel):
    """Everything the decision is given. A doubled key is refused."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contracts: tuple[ModelBootContractFacts, ...]
    topic_readings: tuple[ModelBootTopicReading, ...] = Field(default=())
    priority_contracts: tuple[str, ...] = Field(default=())
    policy: EnumBootDemandPolicy = EnumBootDemandPolicy.ALL
    positions: tuple[ModelBootPartitionPosition, ...] = Field(default=())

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


class ModelBootPositionReason(BaseModel):
    """What the consumer positions say about one contract."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_name: str
    reason: EnumBootPositionReason


class ModelBootJoinPlan(BaseModel):
    """The answer: who joins, in join order, and who is excluded."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    join_order: tuple[str, ...]
    excluded: tuple[ModelBootExclusion, ...]
    position_reasons: tuple[ModelBootPositionReason, ...] = Field(default=())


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
        unreported = ModelBootJoinRequest(
            contracts=(
                contract_facts("joins"),
                contract_facts("unreported", in_report=False),
            ),
            policy=EnumBootDemandPolicy.ALL,
        )
        with pytest.raises(ModelOnexError):
            await self.decide(unreported)

    async def check_priority_contracts_join_first_in_declared_order(self) -> None:
        """Requirement OMN-18087 AC9: priority contracts subscribe before every other contract, under every policy; old code keeps the declared list order."""
        contracts = (
            contract_facts("other_a"),
            contract_facts("other_b"),
            contract_facts("second"),
            contract_facts("first"),
        )
        topic_readings = tuple(
            reading
            for contract in contracts
            for reading in readings_for(contract, EnumBootTopicReading.RETAINED)
        )
        for policy in EnumBootDemandPolicy:
            plan = await self.decide(
                ModelBootJoinRequest(
                    contracts=contracts,
                    topic_readings=topic_readings,
                    priority_contracts=("first", "second"),
                    policy=policy,
                )
            )
            assert plan.join_order == ("first", "second", "other_a", "other_b"), policy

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
        plan = await self.decide(
            ModelBootJoinRequest(
                contracts=(
                    contract_facts("plain"),
                    contract_facts("applier", has_result_applier=True),
                ),
                policy=EnumBootDemandPolicy.ALL,
            )
        )
        assert plan.join_order == ("applier", "plain")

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
            contract_facts("e"),
        )
        request = ModelBootJoinRequest(
            contracts=contracts,
            topic_readings=(
                *readings_for(contracts[0], EnumBootTopicReading.RETAINED),
                *readings_for(contracts[1], EnumBootTopicReading.EMPTY),
                *readings_for(contracts[2], EnumBootTopicReading.UNREADABLE),
                *readings_for(contracts[3], EnumBootTopicReading.RETAINED),
                *readings_for(contracts[4], EnumBootTopicReading.RETAINED),
            ),
            priority_contracts=("c",),
            policy=EnumBootDemandPolicy.IN_USE,
        )
        first = await self.decide(request)
        second = await self.decide(request)
        third = await self.decide(request)
        assert first == second == third

    async def recorded_start(self, record: Mapping[str, Any]) -> None:
        """OMN-28646 AC3: the decision gives every contract the outcome one recorded start gave it."""
        topics = record["topics"]
        watched_topics = record["watched_topics"]
        joined = record["joined"]
        contracts = tuple(
            ModelBootContractFacts(name=name, subscribe_topics=tuple(topics[name]))
            for name in topics
        )
        distinct_topics = sorted(
            {topic for topic_list in topics.values() for topic in topic_list}
        )
        topic_readings = tuple(
            ModelBootTopicReading(
                topic=topic,
                reading=EnumBootTopicReading.EMPTY
                if topic in watched_topics
                else EnumBootTopicReading.RETAINED,
            )
            for topic in distinct_topics
        )
        request = ModelBootJoinRequest(
            contracts=contracts,
            topic_readings=topic_readings,
            priority_contracts=tuple(record["priority_contracts"]),
            policy=EnumBootDemandPolicy.GATE_REQUIRED,
        )
        plan = await self.decide(request)
        assert len(joined) == record["boot_count"]
        assert len(topics) - len(joined) == record["deferred_count"]
        excluded_by_name = {
            excluded.contract_name: excluded.reason for excluded in plan.excluded
        }
        mismatching = []
        for name in topics:
            actual = (name in plan.join_order, excluded_by_name.get(name))
            expected = (
                (True, None)
                if name in joined
                else (False, EnumContractAttachExclusionReason.DEMAND_DEFERRED)
            )
            if actual != expected:
                mismatching.append(name)
        assert mismatching == [], mismatching
        assert all(name in topics for name in plan.join_order)
        assert all(excluded.contract_name in topics for excluded in plan.excluded)


class BootJoinDifferenceChecks:
    """The named differences from the old code. ``decide`` is the decision under test."""

    def __init__(self, decide: BootJoinDecision) -> None:
        self.decide = decide

    async def check_difference_a_caught_up_group_waits(self) -> None:
        """OMN-28570 AC1: a group behind joins and a caught-up group waits; boundary committed == end-1 vs committed == end."""
        behind = contract_facts("behind")
        caught_up = contract_facts("caught_up")
        plan = await self.decide(
            ModelBootJoinRequest(
                contracts=(behind, caught_up),
                topic_readings=(
                    ModelBootTopicReading(
                        topic=behind.subscribe_topics[0],
                        reading=EnumBootTopicReading.RETAINED,
                    ),
                    ModelBootTopicReading(
                        topic=caught_up.subscribe_topics[0],
                        reading=EnumBootTopicReading.RETAINED,
                    ),
                ),
                policy=EnumBootDemandPolicy.IN_USE,
                positions=(
                    ModelBootPartitionPosition(
                        contract_name="behind",
                        topic=behind.subscribe_topics[0],
                        partition=0,
                        state=EnumBootPartitionState.READ,
                        committed=9,
                        oldest=0,
                        end=10,
                    ),
                    ModelBootPartitionPosition(
                        contract_name="caught_up",
                        topic=caught_up.subscribe_topics[0],
                        partition=0,
                        state=EnumBootPartitionState.READ,
                        committed=10,
                        oldest=0,
                        end=10,
                    ),
                ),
            )
        )
        assert plan.join_order == ("behind",), "caught-up contract joined at boot"

    async def check_difference_each_position_state_has_its_own_reason(self) -> None:
        """OMN-28570 AC2: each position state has its own reason; boundary committed below oldest for EXPIRED vs committed == end+1 for BEYOND_END."""
        never_stored = contract_facts("never_stored")
        expired = contract_facts("expired")
        beyond_end = contract_facts("beyond_end")
        unreadable = contract_facts("unreadable")
        plan = await self.decide(
            ModelBootJoinRequest(
                contracts=(never_stored, expired, beyond_end, unreadable),
                topic_readings=(
                    ModelBootTopicReading(
                        topic=never_stored.subscribe_topics[0],
                        reading=EnumBootTopicReading.RETAINED,
                    ),
                    ModelBootTopicReading(
                        topic=expired.subscribe_topics[0],
                        reading=EnumBootTopicReading.RETAINED,
                    ),
                    ModelBootTopicReading(
                        topic=beyond_end.subscribe_topics[0],
                        reading=EnumBootTopicReading.RETAINED,
                    ),
                    ModelBootTopicReading(
                        topic=unreadable.subscribe_topics[0],
                        reading=EnumBootTopicReading.RETAINED,
                    ),
                ),
                policy=EnumBootDemandPolicy.IN_USE,
                positions=(
                    ModelBootPartitionPosition(
                        contract_name="never_stored",
                        topic=never_stored.subscribe_topics[0],
                        partition=0,
                        state=EnumBootPartitionState.NEVER_STORED,
                        committed=None,
                        oldest=0,
                        end=10,
                    ),
                    ModelBootPartitionPosition(
                        contract_name="expired",
                        topic=expired.subscribe_topics[0],
                        partition=0,
                        state=EnumBootPartitionState.EXPIRED,
                        committed=3,
                        oldest=5,
                        end=10,
                    ),
                    ModelBootPartitionPosition(
                        contract_name="beyond_end",
                        topic=beyond_end.subscribe_topics[0],
                        partition=0,
                        state=EnumBootPartitionState.BEYOND_END,
                        committed=11,
                        oldest=0,
                        end=10,
                    ),
                    ModelBootPartitionPosition(
                        contract_name="unreadable",
                        topic=unreadable.subscribe_topics[0],
                        partition=0,
                        state=EnumBootPartitionState.UNREADABLE,
                        committed=None,
                        oldest=0,
                        end=10,
                    ),
                ),
            )
        )
        assert {r.contract_name: r.reason for r in plan.position_reasons} == {
            "never_stored": EnumBootPositionReason.NEVER_STORED,
            "expired": EnumBootPositionReason.EXPIRED,
            "beyond_end": EnumBootPositionReason.BEYOND_END,
            "unreadable": EnumBootPositionReason.UNREADABLE,
        }, "position state has no reason of its own"

    async def check_difference_another_groups_position_changes_nothing(self) -> None:
        """OMN-28570 AC3: another group's position changes nothing; boundary two groups on the same partition 0 of one shared topic."""
        shared = contract_facts("shared").subscribe_topics[0]
        behind = ModelBootContractFacts(name="behind", subscribe_topics=(shared,))
        caught_up = ModelBootContractFacts(name="caught_up", subscribe_topics=(shared,))
        plan = await self.decide(
            ModelBootJoinRequest(
                contracts=(behind, caught_up),
                topic_readings=(
                    ModelBootTopicReading(
                        topic=shared,
                        reading=EnumBootTopicReading.RETAINED,
                    ),
                ),
                policy=EnumBootDemandPolicy.IN_USE,
                positions=(
                    ModelBootPartitionPosition(
                        contract_name="behind",
                        topic=shared,
                        partition=0,
                        state=EnumBootPartitionState.READ,
                        committed=9,
                        oldest=0,
                        end=10,
                    ),
                    ModelBootPartitionPosition(
                        contract_name="caught_up",
                        topic=shared,
                        partition=0,
                        state=EnumBootPartitionState.READ,
                        committed=10,
                        oldest=0,
                        end=10,
                    ),
                ),
            )
        )
        assert plan.join_order == ("behind",), (
            "another group's position changed the answer"
        )

    async def check_difference_one_lagging_partition_is_enough(self) -> None:
        """OMN-28570 AC1 and AC2: one lagging partition is enough; boundary committed == oldest < end on one partition vs committed == end on all partitions."""
        lagging = contract_facts("lagging")
        level = contract_facts("level")
        plan = await self.decide(
            ModelBootJoinRequest(
                contracts=(lagging, level),
                topic_readings=(
                    ModelBootTopicReading(
                        topic=lagging.subscribe_topics[0],
                        reading=EnumBootTopicReading.RETAINED,
                    ),
                    ModelBootTopicReading(
                        topic=level.subscribe_topics[0],
                        reading=EnumBootTopicReading.RETAINED,
                    ),
                ),
                policy=EnumBootDemandPolicy.IN_USE,
                positions=(
                    ModelBootPartitionPosition(
                        contract_name="lagging",
                        topic=lagging.subscribe_topics[0],
                        partition=0,
                        state=EnumBootPartitionState.READ,
                        committed=10,
                        oldest=0,
                        end=10,
                    ),
                    ModelBootPartitionPosition(
                        contract_name="lagging",
                        topic=lagging.subscribe_topics[0],
                        partition=1,
                        state=EnumBootPartitionState.READ,
                        committed=10,
                        oldest=0,
                        end=10,
                    ),
                    ModelBootPartitionPosition(
                        contract_name="lagging",
                        topic=lagging.subscribe_topics[0],
                        partition=2,
                        state=EnumBootPartitionState.READ,
                        committed=2,
                        oldest=2,
                        end=10,
                    ),
                    ModelBootPartitionPosition(
                        contract_name="level",
                        topic=level.subscribe_topics[0],
                        partition=0,
                        state=EnumBootPartitionState.READ,
                        committed=10,
                        oldest=0,
                        end=10,
                    ),
                    ModelBootPartitionPosition(
                        contract_name="level",
                        topic=level.subscribe_topics[0],
                        partition=1,
                        state=EnumBootPartitionState.READ,
                        committed=10,
                        oldest=0,
                        end=10,
                    ),
                    ModelBootPartitionPosition(
                        contract_name="level",
                        topic=level.subscribe_topics[0],
                        partition=2,
                        state=EnumBootPartitionState.READ,
                        committed=10,
                        oldest=0,
                        end=10,
                    ),
                ),
            )
        )
        assert plan.join_order == ("lagging",), (
            "a fully caught-up contract joined beside a lagging one"
        )
