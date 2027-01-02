# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28646: the boot join checks, green on the old code, red on planted faults."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from omnibase_infra.event_bus.enum_contract_attach_exclusion_reason import (
    EnumContractAttachExclusionReason,
)
from tests.helpers.boot_join_plan_checks import (
    BootJoinDecision,
    BootJoinDifferenceChecks,
    BootJoinPlanChecks,
    EnumBootDemandPolicy,
    EnumBootPartitionState,
    EnumBootPositionReason,
    EnumBootTopicReading,
    ModelBootExclusion,
    ModelBootJoinPlan,
    ModelBootJoinRequest,
    ModelBootPositionReason,
    ModelBootTopicReading,
    contract_facts,
)
from tests.helpers.boot_join_plan_old_code import decide_with_old_code, join_order_of

pytestmark = pytest.mark.unit

CHECK_NAMES = tuple(
    sorted(n for n in vars(BootJoinPlanChecks) if n.startswith("check_"))
)


def drops_a_contract(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: one contract is dropped from the answer."""

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        plan = await decide(request)
        if plan.excluded:
            return plan.model_copy(update={"excluded": plan.excluded[:-1]})
        return plan.model_copy(update={"join_order": plan.join_order[:-1]})

    return faulty


def swaps_two_reasons(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: two reasons are swapped in the order."""

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        plan = await decide(request)
        plugin_managed = {c.name: c.plugin_managed for c in request.contracts}
        excluded = tuple(
            exclusion.model_copy(
                update={"reason": EnumContractAttachExclusionReason.PLUGIN_MANAGED}
            )
            if plugin_managed.get(exclusion.contract_name, False)
            else exclusion
            for exclusion in plan.excluded
        )
        return plan.model_copy(update={"excluded": excluded})

    return faulty


def renames_a_reason(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: one reason is reported as another."""

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        plan = await decide(request)
        return plan.model_copy(
            update={
                "excluded": tuple(
                    exclusion.model_copy(
                        update={
                            "reason": EnumContractAttachExclusionReason.NO_DISPATCHERS_REGISTERED
                        }
                    )
                    if exclusion.reason
                    is EnumContractAttachExclusionReason.NO_LIVE_DISPATCHER
                    else exclusion
                    for exclusion in plan.excluded
                )
            }
        )

    return faulty


def swallows_the_refusal(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: a contract the manifest lacks is silently left out instead of refused."""

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        changed = request.model_copy(
            update={
                "contracts": tuple(
                    contract for contract in request.contracts if contract.in_manifest
                )
            }
        )
        return await decide(changed)

    return faulty


def breaks_priority_order(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: the priority order is broken."""

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        return await decide(
            request.model_copy(
                update={
                    "priority_contracts": tuple(reversed(request.priority_contracts))
                }
            )
        )

    return faulty


def ignores_result_appliers(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: result appliers no longer move a contract forward."""

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        return await decide(
            request.model_copy(
                update={
                    "contracts": tuple(
                        c.model_copy(update={"has_result_applier": False})
                        for c in request.contracts
                    )
                }
            )
        )

    return faulty


def makes_priority_wait_for_a_record(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: a priority contract waits for a record."""

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        return await decide(request.model_copy(update={"priority_contracts": ()}))

    return faulty


def lets_priority_override_an_exclusion(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: a priority contract skips the structural exclusions."""

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        contracts = tuple(
            contract.model_copy(
                update={
                    "wired": True,
                    "plugin_managed": False,
                    "all_dispatchers_noop": False,
                }
            )
            if contract.name in request.priority_contracts
            else contract
            for contract in request.contracts
        )
        return await decide(request.model_copy(update={"contracts": contracts}))

    return faulty


def treats_empty_as_retained(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: an empty topic is treated as holding a record."""

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        changed = request.model_copy(
            update={
                "topic_readings": tuple(
                    r.model_copy(update={"reading": EnumBootTopicReading.RETAINED})
                    if r.reading is EnumBootTopicReading.EMPTY
                    else r
                    for r in request.topic_readings
                )
            }
        )
        return await decide(changed)

    return faulty


def treats_unreadable_as_empty(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: an unreadable topic is treated as empty."""

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        changed = tuple(
            r.model_copy(update={"reading": EnumBootTopicReading.EMPTY})
            if r.reading is EnumBootTopicReading.UNREADABLE
            else r
            for r in request.topic_readings
        )
        return await decide(request.model_copy(update={"topic_readings": changed}))

    return faulty


def treats_gate_required_as_in_use(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: gate_required behaves like in_use."""

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        if request.policy is EnumBootDemandPolicy.GATE_REQUIRED:
            request = request.model_copy(update={"policy": EnumBootDemandPolicy.IN_USE})
        return await decide(request)

    return faulty


def defers_without_a_demand_source(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: demand is applied although the policy is all."""

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        if request.policy is EnumBootDemandPolicy.ALL:
            request = request.model_copy(update={"policy": EnumBootDemandPolicy.IN_USE})
        return await decide(request)

    return faulty


def answers_differently_each_time(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: the same input gives a different answer."""

    count = [0]

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        plan = await decide(request)
        count[0] += 1
        if count[0] % 2 == 0:
            return plan.model_copy(
                update={"join_order": tuple(reversed(plan.join_order))}
            )
        return plan

    return faulty


PLANTED_FAULTS = {
    "check_every_contract_gets_exactly_one_outcome": drops_a_contract,
    "check_reasons_are_given_in_their_order": swaps_two_reasons,
    "check_each_exclusion_reason_is_given": renames_a_reason,
    "check_manifest_report_mismatch_is_refused": swallows_the_refusal,
    "check_priority_contracts_join_first_in_declared_order": breaks_priority_order,
    "check_applier_contracts_join_before_the_backlog": ignores_result_appliers,
    "check_priority_contract_joins_on_an_empty_topic": makes_priority_wait_for_a_record,
    "check_priority_does_not_override_an_exclusion": lets_priority_override_an_exclusion,
    "check_idle_topics_are_deferred": treats_empty_as_retained,
    "check_unreadable_topic_joins_at_boot": treats_unreadable_as_empty,
    "check_gate_required_defers_a_retained_event_contract": treats_gate_required_as_in_use,
    "check_without_demand_every_eligible_contract_joins": defers_without_a_demand_source,
    "check_the_same_input_gives_the_same_answer": answers_differently_each_time,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("check_name", CHECK_NAMES)
async def test_old_code_passes_check(check_name: str) -> None:
    """The old code passes each shared check (OMN-28646 AC1)."""

    checks = BootJoinPlanChecks(decide_with_old_code)
    await getattr(checks, check_name)()


def test_old_code_doubled_key_is_refused() -> None:
    """A doubled contract name, topic reading or priority name is refused by the request record."""
    joins = contract_facts("joins")
    with pytest.raises(ValidationError, match="doubled"):
        ModelBootJoinRequest(contracts=(joins, joins))
    with pytest.raises(ValidationError, match="doubled"):
        ModelBootJoinRequest(
            contracts=(joins,),
            topic_readings=(
                ModelBootTopicReading(topic="t", reading=EnumBootTopicReading.EMPTY),
                ModelBootTopicReading(topic="t", reading=EnumBootTopicReading.EMPTY),
            ),
        )
    with pytest.raises(ValidationError, match="doubled"):
        ModelBootJoinRequest(contracts=(joins,), priority_contracts=("joins", "joins"))


@pytest.mark.asyncio
@pytest.mark.parametrize("check_name", CHECK_NAMES)
async def test_planted_fault_turns_its_check_red(check_name: str) -> None:
    """Each check goes red on its planted fault (OMN-28646 AC2)."""
    faulty = PLANTED_FAULTS[check_name](decide_with_old_code)
    checks = BootJoinPlanChecks(faulty)
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        await getattr(checks, check_name)()


def test_planted_fault_table_covers_every_check() -> None:
    """A check without a planted fault is refused (OMN-28646 AC2)."""

    assert sorted(PLANTED_FAULTS) == list(CHECK_NAMES)


def puts_priority_last_under_demand(decide: BootJoinDecision) -> BootJoinDecision:
    """Planted fault: with a demand source, priority contracts join last."""

    async def faulty(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        plan = await decide(request)
        if request.policy is EnumBootDemandPolicy.ALL:
            return plan
        order = sorted(plan.join_order, key=lambda n: n in request.priority_contracts)
        return plan.model_copy(update={"join_order": tuple(order)})

    return faulty


@pytest.mark.asyncio
async def test_planted_fault_priority_last_under_demand_turns_red() -> None:
    """The priority order is checked under every policy, not only ``all``."""
    checks = BootJoinPlanChecks(puts_priority_last_under_demand(decide_with_old_code))
    with pytest.raises(AssertionError):
        await checks.check_priority_contracts_join_first_in_declared_order()


def test_old_code_join_order_shows_a_repeated_attach() -> None:
    """A contract attached twice on one topic is visible; two topics are one join."""
    assert join_order_of((("a", "t"), ("a", "t"))) == ("a", "a")
    assert join_order_of((("a", "t"), ("a", "u"), ("b", "t"))) == ("a", "b")


async def reference_decide(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
    join_order = []
    excluded = []
    position_reasons = []
    for contract in request.contracts:
        rows = [row for row in request.positions if row.contract_name == contract.name]
        non_read = next(
            (row for row in rows if row.state != EnumBootPartitionState.READ), None
        )
        if non_read is not None:
            join_order.append(contract.name)
            position_reasons.append(
                ModelBootPositionReason(
                    contract_name=contract.name,
                    reason=EnumBootPositionReason[non_read.state.name],
                )
            )
        elif any(
            row.state == EnumBootPartitionState.READ
            and row.committed is not None
            and row.committed < row.end
            for row in rows
        ):
            join_order.append(contract.name)
            position_reasons.append(
                ModelBootPositionReason(
                    contract_name=contract.name, reason=EnumBootPositionReason.BEHIND
                )
            )
        else:
            excluded.append(
                ModelBootExclusion(
                    contract_name=contract.name,
                    reason=EnumContractAttachExclusionReason.DEMAND_DEFERRED,
                )
            )
            position_reasons.append(
                ModelBootPositionReason(
                    contract_name=contract.name, reason=EnumBootPositionReason.CAUGHT_UP
                )
            )
    return ModelBootJoinPlan(
        join_order=tuple(join_order),
        excluded=tuple(excluded),
        position_reasons=tuple(position_reasons),
    )


def fault_caught_up_counts_as_behind(decide: BootJoinDecision) -> BootJoinDecision:
    async def wrapped(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        positions = tuple(
            row.model_copy(update={"committed": row.end - 1})
            if row.state == EnumBootPartitionState.READ and row.committed == row.end
            else row
            for row in request.positions
        )
        return await decide(request.model_copy(update={"positions": positions}))

    return wrapped


def fault_expired_reads_as_never_stored(decide: BootJoinDecision) -> BootJoinDecision:
    async def wrapped(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        positions = tuple(
            row.model_copy(update={"state": EnumBootPartitionState.NEVER_STORED})
            if row.state == EnumBootPartitionState.EXPIRED
            else row
            for row in request.positions
        )
        return await decide(request.model_copy(update={"positions": positions}))

    return wrapped


def fault_uses_another_groups_position(decide: BootJoinDecision) -> BootJoinDecision:
    async def wrapped(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        positions = list(request.positions)
        for contract in request.contracts:
            for row in request.positions:
                if (
                    row.contract_name != contract.name
                    and row.topic in contract.subscribe_topics
                ):
                    positions.append(
                        row.model_copy(update={"contract_name": contract.name})
                    )
        return await decide(request.model_copy(update={"positions": tuple(positions)}))

    return wrapped


def fault_looks_only_at_partition_zero(decide: BootJoinDecision) -> BootJoinDecision:
    async def wrapped(request: ModelBootJoinRequest) -> ModelBootJoinPlan:
        positions = tuple(row for row in request.positions if row.partition == 0)
        return await decide(request.model_copy(update={"positions": positions}))

    return wrapped


DIFFERENCES = {
    "check_difference_a_caught_up_group_waits": (
        fault_caught_up_counts_as_behind,
        "caught-up contract joined at boot",
    ),
    "check_difference_each_position_state_has_its_own_reason": (
        fault_expired_reads_as_never_stored,
        "position state has no reason of its own",
    ),
    "check_difference_another_groups_position_changes_nothing": (
        fault_uses_another_groups_position,
        "another group's position changed the answer",
    ),
    "check_difference_one_lagging_partition_is_enough": (
        fault_looks_only_at_partition_zero,
        "a fully caught-up contract joined beside a lagging one",
    ),
}
DIFFERENCE_NAMES = tuple(
    sorted(n for n in vars(BootJoinDifferenceChecks) if n.startswith("check_"))
)


@pytest.mark.asyncio
@pytest.mark.parametrize("check_name", DIFFERENCE_NAMES)
async def test_named_difference_is_red_on_the_current_code(check_name: str) -> None:
    """The current code fails each named difference for the named reason (AC4)."""
    checks = BootJoinDifferenceChecks(decide_with_old_code)
    with pytest.raises(AssertionError, match=DIFFERENCES[check_name][1]):
        await getattr(checks, check_name)()


@pytest.mark.asyncio
@pytest.mark.parametrize("check_name", DIFFERENCE_NAMES)
async def test_named_difference_is_green_on_the_reference(check_name: str) -> None:
    """The independent reference passes each named difference (AC4)."""
    await getattr(BootJoinDifferenceChecks(reference_decide), check_name)()


@pytest.mark.asyncio
@pytest.mark.parametrize("check_name", DIFFERENCE_NAMES)
async def test_named_difference_planted_fault_turns_red(check_name: str) -> None:
    """A fault planted on the reference turns its difference check red (AC4)."""
    fault, reason = DIFFERENCES[check_name]
    with pytest.raises(AssertionError, match=reason):
        await getattr(BootJoinDifferenceChecks(fault(reference_decide)), check_name)()


def test_named_difference_table_covers_every_check() -> None:
    """A difference check without a reason and a planted fault is refused."""
    assert sorted(DIFFERENCES) == list(DIFFERENCE_NAMES)
