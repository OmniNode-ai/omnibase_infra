# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27241 AC1: the pool placement refuses a stable target from raw bus-host specs.

Drives ``bus_hosts`` with the ``NAME=TARGET`` strings a caller passes on the
command line; a stable lane in either half is refused with the typed reason,
and a pre-PR slot name is accepted.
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


@pytest.mark.parametrize(
    "spec",
    [
        "omnibase-infra=host-a",
        "host-a=omnibase-infra-lakshman",
        "omnibase-infra-prod=host-b",
    ],
)
def test_stable_spec_is_refused_with_typed_reason(spec: str) -> None:
    with pytest.raises(PreprPoolTargetRefusedError) as err:
        ModelPreprPoolPlacement.bus_hosts([spec], known=[])
    assert err.value.reason is EnumPreprPoolRefusalReason.STABLE_TARGET


def test_prepr_slot_and_plain_host_are_accepted() -> None:
    specs = ["omnibase-infra-prepr-3=host-a", "host-b=host-b"]
    assert ModelPreprPoolPlacement.bus_hosts(specs, known=[]) == [
        ("omnibase-infra-prepr-3", "host-a"),
        ("host-b", "host-b"),
    ]
