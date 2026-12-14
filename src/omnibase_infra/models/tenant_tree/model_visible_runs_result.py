# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Result: the runs the viewer may read."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.tenant_tree.model_tenant_run import ModelTenantRun


class ModelVisibleRunsResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    runs: tuple[ModelTenantRun, ...] = ()
