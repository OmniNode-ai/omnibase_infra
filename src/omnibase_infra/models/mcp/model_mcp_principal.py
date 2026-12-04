# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Verified identity passed from the MCP HTTP boundary to the tool hooks."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict


class ModelMcpPrincipal(BaseModel):
    """The authenticated agent, its tenant and the grant used for this request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    credential_id: UUID
    tenant_id: UUID
    agent_id: UUID
