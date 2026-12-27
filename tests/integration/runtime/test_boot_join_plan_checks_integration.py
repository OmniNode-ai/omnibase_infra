# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28646: the boot join checks over real wiring and boot subscription."""

from __future__ import annotations

import pytest

from tests.helpers.boot_join_plan_checks import BootJoinPlanChecks
from tests.helpers.boot_join_plan_old_code import decide_with_old_code

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "check_name",
    sorted(n for n in vars(BootJoinPlanChecks) if n.startswith("check_")),
)
async def test_old_code_boot_subscription_passes_check(check_name: str) -> None:
    """``wire_from_manifest`` then ``subscribe_wired_contract_topics`` pass each check."""
    await getattr(BootJoinPlanChecks(decide_with_old_code), check_name)()
