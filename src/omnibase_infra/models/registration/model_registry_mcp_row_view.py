# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The fields of a registry row the MCP listing predicate reads (OMN-26842)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.enums import EnumRegistrationState


class ModelRegistryMcpRowView(BaseModel):
    """One projected row, reduced to what listing decides on."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    node_id: str = Field(min_length=1, description="The node's own id")
    announcer_id: str = Field(min_length=1, description="Runtime that announced it")
    state: EnumRegistrationState = Field(description="Registration state")
    withdrawn: bool = Field(
        default=False, description="Withdrawn by its announcer's roster commit"
    )
    mcp_enabled: bool = Field(
        description="capabilities.mcp_enabled, derived from the contract's mcp.expose"
    )
    generation: int | None = Field(
        default=None,
        ge=1,
        description="Announcer generation stamped on the row; None when unstamped",
    )
