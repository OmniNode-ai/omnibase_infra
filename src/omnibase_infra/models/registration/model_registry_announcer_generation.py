# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One announcer's committed generation and sealed roster (OMN-26842)."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ModelRegistryAnnouncerGeneration(BaseModel):
    """The registry's durable record of what an announcer has committed.

    A generation is committed by one roster_complete event whose digest matched
    the pending rows; ``sealed_roster`` is that event's node ids.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    announcer_id: UUID = Field(description="Announcing runtime id")
    committed_generation: int = Field(
        default=0, ge=0, description="Highest committed generation; 0 means none"
    )
    sealed_roster: tuple[UUID, ...] = Field(
        default=(), description="Node ids of the committed roster"
    )
