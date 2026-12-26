# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One service's line of the database connection declaration (OMN-19415)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["ModelDbServiceDeclaration"]


class ModelDbServiceDeclaration(BaseModel):
    """Which process a service is and which pools one copy of it opens."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    runtime_profile: str = Field(..., min_length=1)
    pools: dict[str, int] = Field(..., min_length=1)
