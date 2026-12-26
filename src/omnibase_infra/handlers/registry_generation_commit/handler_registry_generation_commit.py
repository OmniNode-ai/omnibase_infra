# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Generation claim, staged roster and commit transition (OMN-26842, T5)."""

from __future__ import annotations

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.enums.enum_registry_generation_event_kind import (
    EnumRegistryGenerationEventKind,
)
from omnibase_infra.enums.enum_registry_generation_outcome import (
    EnumRegistryGenerationOutcome,
)
from omnibase_infra.models.registration.model_registry_generation_request import (
    ModelRegistryGenerationRequest,
)
from omnibase_infra.models.registration.model_registry_generation_result import (
    ModelRegistryGenerationResult,
)


class HandlerRegistryGenerationCommit:
    """Apply one generation event to one announcer's state; pure, no I/O."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.COMPUTE

    def handle(
        self, request: ModelRegistryGenerationRequest
    ) -> ModelRegistryGenerationResult:
        state = request.state
        event = request.event
        kind = event.kind
        outcome = EnumRegistryGenerationOutcome

        def unchanged(
            result_outcome: EnumRegistryGenerationOutcome,
        ) -> ModelRegistryGenerationResult:
            return ModelRegistryGenerationResult(state=state, outcome=result_outcome)

        if kind is EnumRegistryGenerationEventKind.CLAIM:
            if event.boot_id == state.claimed_boot_id:
                return unchanged(outcome.ALREADY_CLAIMED)
            new_state = state.model_copy(
                update={
                    "claimed_generation": state.claimed_generation + 1,
                    "claimed_boot_id": event.boot_id,
                    "pending": (),
                }
            )
            return ModelRegistryGenerationResult(
                state=new_state, outcome=outcome.CLAIMED
            )

        # ANNOUNCE and ROSTER_COMPLETE
        g = event.generation
        assert g is not None  # validated by event model
        if g < state.claimed_generation:
            return unchanged(outcome.STALE_GENERATION)
        if g > state.claimed_generation:
            return unchanged(outcome.UNCLAIMED_GENERATION)

        if kind is EnumRegistryGenerationEventKind.ANNOUNCE:
            row = event.row
            assert row is not None
            if g == state.committed_generation:
                if row.node_id in state.sealed_roster:
                    return unchanged(outcome.ALREADY_COMMITTED)
                return unchanged(outcome.OUTSIDE_SEALED_ROSTER)
            staged = row.model_copy(update={"generation": g, "withdrawn": False})
            pending = tuple(
                staged if existing.node_id == row.node_id else existing
                for existing in state.pending
            )
            if all(existing.node_id != row.node_id for existing in state.pending):
                pending = (*pending, staged)
            new_state = state.model_copy(update={"pending": pending})
            return ModelRegistryGenerationResult(
                state=new_state, outcome=outcome.STAGED
            )

        # ROSTER_COMPLETE
        if g <= state.committed_generation:
            return unchanged(outcome.ALREADY_COMMITTED)
        if event.digest_of(state.pending) != event.roster_digest:
            return unchanged(outcome.DIGEST_MISMATCH)
        pending_ids = {r.node_id for r in state.pending}
        rows = [
            *state.pending,
            *(
                r.model_copy(update={"withdrawn": True})
                for r in state.rows
                if r.node_id not in pending_ids
            ),
        ]
        rows.sort(key=lambda r: str(r.node_id))
        sealed = tuple(sorted(pending_ids, key=str))
        new_state = state.model_copy(
            update={
                "rows": tuple(rows),
                "committed_generation": g,
                "sealed_roster": sealed,
                "pending": (),
            }
        )
        return ModelRegistryGenerationResult(state=new_state, outcome=outcome.COMMITTED)
