# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One node of the tenant tree: the OmniNode tenant or a subtenant."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class ModelTenantTreeNode(BaseModel):
    """A tenant or subtenant; a subtenant names its parent in parent_tenant_id."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    tenant_id: UUID
    kind: Literal["tenant", "subtenant"]
    parent_tenant_id: UUID | None = None
