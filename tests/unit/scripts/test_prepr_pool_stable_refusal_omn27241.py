# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A lab proof never names a lab stable address as its target (OMN-27241 AC1).

Lab stable runs only promoted releases (RULING 2026-12-10T18:24:08Z); every PR
proof runs on the integration lane or a pre-PR slot. The placement refuses a
target that names a stable lane, with a typed reason a caller branches on.
"""

from __future__ import annotations

import pytest

from omnibase_infra.enums.enum_prepr_pool_refusal_reason import (
    EnumPreprPoolRefusalReason,
)
from omnibase_infra.models.prepr_pool import (
    ModelPreprPoolPlacement,
    PreprPoolTargetRefusedError,
)
from tests.unit.scripts.test_prepr_runtime_pool_omn18893 import CFG, pool

pytestmark = pytest.mark.unit

STABLE = [
    "omnibase-infra",
    "omnibase-infra-prod",
    "omnibase-infra-lakshman",
    "omnibase-infra-a-future-stable-lane",
]


@pytest.mark.parametrize("target", STABLE)
def test_a_stable_lane_named_as_a_target_is_refused_with_a_typed_reason(
    target: str,
) -> None:
    with pytest.raises(PreprPoolTargetRefusedError) as raised:
        ModelPreprPoolPlacement.refuse_stable_target(target)
    assert raised.value.reason is EnumPreprPoolRefusalReason.STABLE_TARGET
    assert target in str(raised.value)


@pytest.mark.parametrize("spec", [f"{t}=192.0.2.9" for t in STABLE])
def test_a_bus_host_named_for_a_stable_lane_is_refused(spec: str) -> None:
    with pytest.raises(PreprPoolTargetRefusedError):
        pool.with_bus_hosts(CFG, [spec])


def test_a_bus_host_whose_target_is_a_stable_lane_is_refused() -> None:
    with pytest.raises(PreprPoolTargetRefusedError):
        pool.with_bus_hosts(CFG, ["bus-a=omnibase-infra-prod"])


@pytest.mark.parametrize(
    "target",
    [
        "omnibase-infra-local",
        "omnibase-infra-integration",
        "omnibase-infra-prepr-3",
        "omnibase-infra-prepr-4",
        "bus-a",
    ],
)
def test_a_slot_or_ordinary_host_is_not_refused(target: str) -> None:
    ModelPreprPoolPlacement.refuse_stable_target(target)  # positive control
    assert pool.with_bus_hosts(CFG, [f"{target}=192.0.2.77"]).hosts
