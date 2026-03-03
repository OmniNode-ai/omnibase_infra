# SPDX-License-Identifier: MIT
# Copyright (c) 2026 OmniNode Team
"""Setup event model for the setup orchestrator.

Ticket: OMN-3491
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from omnibase_infra.nodes.node_setup_orchestrator.constants.setup_event_types import (
    SETUP_EVENT_TYPES,
)


class ModelSetupEvent(BaseModel):
    """A single setup lifecycle event emitted by the orchestrator.

    Frozen and immutable. ``extra=forbid`` enforces the strict contract
    that only declared fields are permitted — no ad-hoc payload injection.

    The ``event_type`` field is validated against ``SETUP_EVENT_TYPES`` at
    construction time to ensure only known event types are emitted.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    event_type: str = Field(
        ...,
        description="Event type string; must be one of SETUP_EVENT_TYPES.",
    )
    payload: dict[str, object] = Field(
        default_factory=dict,
        description="Optional structured payload for the event.",
    )

    @field_validator("event_type")
    @classmethod
    def _validate_event_type(cls, v: str) -> str:
        if v not in SETUP_EVENT_TYPES:
            raise ValueError(
                f"Unknown event_type {v!r}. Must be one of: {sorted(SETUP_EVENT_TYPES)}"
            )
        return v


__all__: list[str] = ["ModelSetupEvent"]
