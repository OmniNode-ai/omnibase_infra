# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to decide whether one registry row is listed (OMN-26842)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.registration.model_registry_announcer_generation import (
    ModelRegistryAnnouncerGeneration,
)
from omnibase_infra.models.registration.model_registry_mcp_row_view import (
    ModelRegistryMcpRowView,
)


class ModelRegistryMcpListingRequest(BaseModel):
    """A row and its announcer's committed record (None: nothing committed yet)."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    row: ModelRegistryMcpRowView
    announcer: ModelRegistryAnnouncerGeneration | None = Field(
        default=None, description="The row announcer's record; None when none exists"
    )
