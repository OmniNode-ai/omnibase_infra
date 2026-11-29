# SPDX-FileCopyrightText: 2026 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Verified identity passed from the MCP HTTP boundary to the tool hooks."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ModelMcpPrincipal(BaseModel):
    """The authenticated agent, its tenant and the grant used for this request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    credential_id: UUID
    tenant_id: str = Field(min_length=1)  # string-id-ok: tenant identifier is a slug
    agent_id: UUID
