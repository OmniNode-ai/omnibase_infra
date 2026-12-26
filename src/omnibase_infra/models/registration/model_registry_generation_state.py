# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One announcer's generation state: counter, staged rows, visible rows (OMN-26842)."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.registration.model_registry_announcer_generation import (
    ModelRegistryAnnouncerGeneration,
)
from omnibase_infra.models.registration.model_registry_mcp_row_view import (
    ModelRegistryMcpRowView,
)


class ModelRegistryGenerationState(BaseModel):
    """State of one announcer; ``pending`` rows are not visible until commit."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    announcer_id: UUID = Field(description="Announcing runtime id")
    claimed_generation: int = Field(default=0, ge=0, description="Highest claimed")
    claimed_boot_id: UUID | None = Field(
        default=None, description="Boot that claimed the highest generation"
    )
    committed_generation: int = Field(default=0, ge=0, description="0 means none")
    sealed_roster: tuple[UUID, ...] = Field(default=(), description="Committed ids")
    pending: tuple[ModelRegistryMcpRowView, ...] = Field(
        default=(), description="Staged rows of the claimed generation"
    )
    rows: tuple[ModelRegistryMcpRowView, ...] = Field(
        default=(), description="Visible rows, the listing predicate's input"
    )

    def announcer_record(self) -> ModelRegistryAnnouncerGeneration:
        """The committed record the listing predicate reads."""
        return ModelRegistryAnnouncerGeneration(
            announcer_id=self.announcer_id,
            committed_generation=self.committed_generation,
            sealed_roster=self.sealed_roster,
        )
