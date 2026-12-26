# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One service's entry of the stored database connection limits (OMN-19415)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["ModelDbServiceLimit"]


class ModelDbServiceLimit(BaseModel):
    """The limit of one service and how many copies of it a rollout runs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pool_max_size: int = Field(..., ge=1, description="Bound of each pool")
    rollout_copies: int = Field(..., ge=1, description="Copies a rollout runs at once")
