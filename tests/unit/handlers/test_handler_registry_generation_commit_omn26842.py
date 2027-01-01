# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""AC3 of OMN-26842: the registration generation writes.

A row must not regress, be withdrawn early, or be promoted from a bad digest.
"""

from __future__ import annotations

import itertools
from uuid import UUID

import pytest

from omnibase_infra.enums import EnumRegistrationState
from omnibase_infra.enums.enum_registry_generation_event_kind import (
    EnumRegistryGenerationEventKind as K,
)
from omnibase_infra.enums.enum_registry_generation_outcome import (
    EnumRegistryGenerationOutcome as O,
)
from omnibase_infra.handlers.registry_generation_commit.handler_registry_generation_commit import (
    HandlerRegistryGenerationCommit,
)
from omnibase_infra.handlers.registry_mcp_listing.handler_registry_mcp_listing import (
    HandlerRegistryMcpListing,
)
from omnibase_infra.models.registration.model_registry_generation_event import (
    ModelRegistryGenerationEvent as Event,
)
from omnibase_infra.models.registration.model_registry_generation_request import (
    ModelRegistryGenerationRequest,
)
from omnibase_infra.models.registration.model_registry_generation_result import (
    ModelRegistryGenerationResult,
)
from omnibase_infra.models.registration.model_registry_generation_state import (
    ModelRegistryGenerationState as State,
)
from omnibase_infra.models.registration.model_registry_mcp_listing_request import (
    ModelRegistryMcpListingRequest,
)
from omnibase_infra.models.registration.model_registry_mcp_row_view import (
    ModelRegistryMcpRowView as Row,
)

pytestmark = pytest.mark.unit

A, B, C = UUID(int=1), UUID(int=2), UUID(int=3)
RT = UUID(int=100)


def _row(node: UUID, enabled: bool = True) -> Row:
    return Row(
        node_id=node,
        announcer_id=RT,
        state=EnumRegistrationState.ACTIVE,
        mcp_enabled=enabled,
    )


def _claim(boot: int) -> Event:
    return Event(kind=K.CLAIM, announcer_id=RT, boot_id=UUID(int=1000 + boot))


def _announce(gen: int, node: UUID, enabled: bool = True) -> Event:
    return Event(
        kind=K.ANNOUNCE, announcer_id=RT, generation=gen, row=_row(node, enabled)
    )


def _complete(gen: int, *rows: Row) -> Event:
    return Event(
        kind=K.ROSTER_COMPLETE,
        announcer_id=RT,
        generation=gen,
        roster_digest=Event.digest_of(rows),
    )


def _apply(state: State, event: Event) -> ModelRegistryGenerationResult:
    return HandlerRegistryGenerationCommit().handle(
        ModelRegistryGenerationRequest(state=state, event=event)
    )


def _run(state: State, *events: Event) -> State:
    for event in events:
        state = _apply(state, event).state
    return state


def _listed(state: State) -> set[UUID]:
    listing = HandlerRegistryMcpListing()
    return {
        row.node_id
        for row in state.rows
        if listing.handle(
            ModelRegistryMcpListingRequest(row=row, announcer=state.announcer_record())
        ).listable
    }


def _committed_boot_one() -> State:
    return _run(
        State(announcer_id=RT),
        _claim(1),
        _announce(1, A),
        _announce(1, B),
        _complete(1, _row(A), _row(B)),
    )


def test_first_commit_promotes_the_staged_rows() -> None:
    state = _run(State(announcer_id=RT), _claim(1), _announce(1, A))
    assert state.rows == ()
    result = _apply(state, _complete(1, _row(A)))
    assert result.outcome is O.COMMITTED
    assert [(r.node_id, r.generation) for r in result.state.rows] == [(A, 1)]
    assert _listed(result.state) == {A}


def test_claim_is_idempotent_per_boot() -> None:
    first = _apply(State(announcer_id=RT), _claim(1))
    again = _apply(first.state, _claim(1))
    assert (first.outcome, again.outcome) == (O.CLAIMED, O.ALREADY_CLAIMED)
    assert again.state.claimed_generation == 1


def test_late_older_announcement_never_regresses_a_row() -> None:
    state = _run(
        _committed_boot_one(),
        _claim(2),
        _announce(2, A),
        _announce(2, B),
        _complete(2, _row(A), _row(B)),
    )
    late = _apply(state, _announce(1, A, enabled=False))
    assert late.outcome is O.STALE_GENERATION
    assert late.state == state
    late_commit = _apply(state, _complete(1, _row(A), _row(B)))
    assert late_commit.outcome is O.STALE_GENERATION
    assert late_commit.state == state


def test_partial_new_boot_withdraws_nothing() -> None:
    state = _committed_boot_one()
    partial = _run(state, _claim(2), _announce(2, A))
    assert partial.rows == state.rows
    assert _listed(partial) == {A, B}


def test_commit_withdraws_only_rows_the_new_roster_omits() -> None:
    state = _run(
        _committed_boot_one(), _claim(2), _announce(2, A), _complete(2, _row(A))
    )
    assert {r.node_id: r.withdrawn for r in state.rows} == {A: False, B: True}
    assert _listed(state) == {A}


@pytest.mark.parametrize(
    "claimed_rows",
    [
        (_row(A), _row(B)),
        (_row(A, enabled=False),),
        (_row(A), _row(C)),
    ],
    ids=["missing-node", "changed-flag", "extra-node"],
)
def test_mismatched_digest_is_not_promoted(claimed_rows: tuple[Row, ...]) -> None:
    state = _run(_committed_boot_one(), _claim(2), _announce(2, A))
    result = _apply(state, _complete(2, *claimed_rows))
    assert result.outcome is O.DIGEST_MISMATCH
    assert result.state == state


def test_announcement_for_a_node_outside_the_sealed_roster_is_rejected() -> None:
    state = _committed_boot_one()
    result = _apply(state, _announce(1, C))
    assert result.outcome is O.OUTSIDE_SEALED_ROSTER
    assert result.state == state
    assert _apply(state, _announce(1, A, False)).outcome is O.ALREADY_COMMITTED


def test_unclaimed_generation_is_refused() -> None:
    state = _committed_boot_one()
    for event in (_announce(5, A), _complete(5, _row(A))):
        result = _apply(state, event)
        assert result.outcome is O.UNCLAIMED_GENERATION
        assert result.state == state


def test_every_delivery_order_of_two_boots_keeps_the_model_properties() -> None:
    """The formal model's properties over all orderings of two boots' messages."""
    boot_one = (_announce(1, A), _announce(1, B), _complete(1, _row(A), _row(B)))
    boot_two = (_announce(2, A), _complete(2, _row(A)), _complete(2, _row(B)))
    start = _run(State(announcer_id=RT), _claim(1))
    commits = 0
    for order in itertools.permutations((*boot_one, *boot_two, _claim(2))):
        state = start
        for event in order:
            before = state
            result = _apply(before, event)
            state = result.state
            assert state.committed_generation >= before.committed_generation
            old = {r.node_id: r.generation for r in before.rows}
            new = {r.node_id: r.generation for r in state.rows}
            assert all((new[n] or 0) >= (old[n] or 0) for n in old)
            if result.outcome is not O.COMMITTED:
                assert state.rows == before.rows
            else:
                commits += 1
                announced = {r.node_id for r in state.rows if not r.withdrawn}
                assert announced == set(state.sealed_roster)
            assert _listed(state) <= set(state.sealed_roster)
    assert commits > 0
