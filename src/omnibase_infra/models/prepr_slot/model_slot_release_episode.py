# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One slot's unfinished release (OMN-18896)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelSlotReleaseEpisode(BaseModel):
    """Whose release it is, since when it is unfinished, and whether it was alarmed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    holder: str = Field(min_length=1)
    since: float = Field(description="Epoch seconds of the first unfinished tick.")
    raised: bool


__all__: list[str] = ["ModelSlotReleaseEpisode"]
