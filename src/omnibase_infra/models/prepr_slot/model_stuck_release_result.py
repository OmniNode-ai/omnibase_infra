# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What one reaper tick means for a slot's release (OMN-18896)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.prepr_slot.model_slot_release_episode import (
    ModelSlotReleaseEpisode,
)


class ModelStuckReleaseResult(BaseModel):
    """The episode to keep, and whether its one alarm is due now."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    episode: ModelSlotReleaseEpisode | None = Field(
        description="None when no release is unfinished."
    )
    alarm_due: bool


__all__: list[str] = ["ModelStuckReleaseResult"]
