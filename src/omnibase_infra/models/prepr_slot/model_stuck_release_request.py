# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One reaper tick's reading of one slot (OMN-18896)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.prepr_slot.model_slot_release_episode import (
    ModelSlotReleaseEpisode,
)


class ModelStuckReleaseRequest(BaseModel):
    """The tick's verdict for a slot and the episode the tick before left."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Literal[
        "REAPED", "ABSENT", "HELD", "BUSY", "INCOMPLETE", "UNKNOWN", "WOULD_REAP"
    ]
    holder: str | None = Field(description="None when the lease could not be read.")
    now: float = Field(description="Epoch seconds of this tick.")
    episode: ModelSlotReleaseEpisode | None


__all__: list[str] = ["ModelStuckReleaseRequest"]
