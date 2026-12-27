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
    BootJoinPlanChecks,
    EnumBootDemandPolicy,
    EnumBootTopicReading,
    ModelBootJoinPlan,
    ModelBootJoinRequest,
    ModelBootTopicReading,
    contract_facts,
)
from tests.helpers.boot_join_plan_old_code import decide_with_old_code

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
