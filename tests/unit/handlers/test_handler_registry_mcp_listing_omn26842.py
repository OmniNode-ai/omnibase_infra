# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The listing predicate hides withdrawn, superseded and unsealed rows (OMN-26842, AC4)."""

from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest

from omnibase_infra.enums import EnumRegistrationState
from omnibase_infra.enums.enum_registry_listing_reason import EnumRegistryListingReason
from omnibase_infra.handlers.registry_mcp_listing.handler_registry_mcp_listing import (
    HandlerRegistryMcpListing,
)
from omnibase_infra.models.registration.model_registry_announcer_generation import (
    ModelRegistryAnnouncerGeneration,
)
from omnibase_infra.models.registration.model_registry_mcp_listing_request import (
    ModelRegistryMcpListingRequest,
)
from omnibase_infra.models.registration.model_registry_mcp_row_view import (
    ModelRegistryMcpRowView,
)

pytestmark = pytest.mark.unit

R = EnumRegistryListingReason

A = UUID(int=1)
B = UUID(int=2)
C = UUID(int=3)
RT = UUID(int=100)


def _decide(
    *,
    committed: int | None,
    roster: tuple[UUID, ...] = (A, B),
    generation: int | None = None,
    node: UUID = A,
    state: EnumRegistrationState = EnumRegistrationState.ACTIVE,
    withdrawn: bool = False,
    enabled: bool = True,
) -> EnumRegistryListingReason:
    announcer = (
        None
        if committed is None
        else ModelRegistryAnnouncerGeneration(
            announcer_id=RT, committed_generation=committed, sealed_roster=roster
        )
    )
    row = ModelRegistryMcpRowView(
        node_id=node,
        announcer_id=RT,
        state=state,
        withdrawn=withdrawn,
        mcp_enabled=enabled,
        generation=generation,
    )
    result = HandlerRegistryMcpListing().handle(
        ModelRegistryMcpListingRequest(row=row, announcer=announcer)
    )
    assert result.listable is result.reason.is_listable
    return result.reason


def test_current_member_of_sealed_roster_is_listed() -> None:
    assert _decide(committed=2, generation=2) is R.LISTABLE


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"committed": 2, "generation": 2, "withdrawn": True}, R.WITHDRAWN),
        ({"committed": 3, "generation": 2}, R.SUPERSEDED),
        ({"committed": 2, "generation": 2, "enabled": False}, R.NOT_MCP_ENABLED),
        (
            {
                "committed": 2,
                "generation": 2,
                "state": EnumRegistrationState.LIVENESS_EXPIRED,
            },
            R.NOT_ACTIVE,
        ),
        ({"committed": 2, "generation": 2, "node": C}, R.OUTSIDE_SEALED_ROSTER),
        ({"committed": 2, "generation": 3}, R.PENDING_COMMIT),
        ({"committed": 2, "generation": None}, R.UNSTAMPED_AFTER_COMMIT),
        ({"committed": 0, "generation": 1}, R.PENDING_COMMIT),
        ({"committed": None, "generation": 1}, R.PENDING_COMMIT),
    ],
)
def test_hidden_rows(kwargs: dict[str, Any], reason: EnumRegistryListingReason) -> None:
    assert _decide(**kwargs) is reason


def test_legacy_unstamped_row_listed_only_before_first_commit() -> None:
    assert _decide(committed=None, generation=None) is R.LEGACY_UNSTAMPED
    assert _decide(committed=0, generation=None) is R.LEGACY_UNSTAMPED
    assert _decide(committed=1, generation=None) is R.UNSTAMPED_AFTER_COMMIT


def test_legacy_row_still_needs_active_and_enabled() -> None:
    assert _decide(committed=None, generation=None, enabled=False) is R.NOT_MCP_ENABLED
    assert (
        _decide(
            committed=None,
            generation=None,
            state=EnumRegistrationState.LIVENESS_EXPIRED,
        )
        is R.NOT_ACTIVE
    )


def test_a_newer_commit_hides_the_older_generation_row() -> None:
    assert _decide(committed=1, generation=1) is R.LISTABLE
    assert _decide(committed=2, generation=1) is R.SUPERSEDED
