# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One pool's place in the database connection budget (OMN-19415)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelDbPoolLimit(BaseModel):
    """One service's stored limit and the copies a rollout runs at once."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    service: str = Field(..., min_length=1)
    max_connections: int = Field(..., ge=1)
    rollout_copies: int = Field(..., ge=1, description="Old and new copies together")


__all__ = ["ModelDbPoolLimit"]
