# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request: which runs does viewer_tenant_id see."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.tenant_tree.model_tenant_run import ModelTenantRun
from omnibase_infra.models.tenant_tree.model_tenant_tree import ModelTenantTree


class ModelVisibleRunsRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    tree: ModelTenantTree
    runs: tuple[ModelTenantRun, ...]
    viewer_tenant_id: UUID
