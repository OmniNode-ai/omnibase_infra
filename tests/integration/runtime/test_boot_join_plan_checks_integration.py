# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28646: the boot join checks over real wiring and boot subscription."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.helpers.boot_join_plan_checks import (
    BootJoinPlanChecks,
    ModelBootJoinPlan,
    ModelBootJoinRequest,
)
from tests.helpers.boot_join_plan_old_code import decide_with_old_code

pytestmark = pytest.mark.integration

# One start of a lab runtime, read from its start-up log: the contracts it
# selected, their subscribe topics, the topics it left idle and the contracts it
# joined. The log counts the topics in use without naming them, so every topic
# outside the idle list is given as holding a record.
_RECORDED_START = (
    Path(__file__).parents[2] / "fixtures" / "boot_join_recorded_start_omn28646.json"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "check_name",
    sorted(n for n in vars(BootJoinPlanChecks) if n.startswith("check_")),
)
async def test_old_code_boot_subscription_passes_check(check_name: str) -> None:
    """``wire_from_manifest`` then ``subscribe_wired_contract_topics`` pass each check."""
    await getattr(BootJoinPlanChecks(decide_with_old_code), check_name)()


async def decide_that_joins_a_deferred_contract(
    request: ModelBootJoinRequest,
) -> ModelBootJoinPlan:
    """Planted fault: one deferred contract joins at boot."""
    plan = await decide_with_old_code(request)
    that = plan.excluded[0]
    return plan.model_copy(
        update={
            "join_order": plan.join_order + (that.contract_name,),
            "excluded": plan.excluded[1:],
        }
    )


@pytest.mark.asyncio
async def test_recorded_start_old_code_gives_every_recorded_outcome() -> None:
    record = json.loads(_RECORDED_START.read_text(encoding="utf-8"))
    await BootJoinPlanChecks(decide_with_old_code).recorded_start(record)


@pytest.mark.asyncio
async def test_recorded_start_planted_fault_turns_red() -> None:
    record = json.loads(_RECORDED_START.read_text(encoding="utf-8"))
    checks = BootJoinPlanChecks(decide_that_joins_a_deferred_contract)
    with pytest.raises(AssertionError):
        await checks.recorded_start(record)
