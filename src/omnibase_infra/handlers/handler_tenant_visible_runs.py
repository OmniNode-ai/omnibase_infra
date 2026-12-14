# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The OmniNode tenant reads every run; a subtenant reads only its own."""

from __future__ import annotations

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.tenant_tree.model_visible_runs_request import (
    ModelVisibleRunsRequest,
)
from omnibase_infra.models.tenant_tree.model_visible_runs_result import (
    ModelVisibleRunsResult,
)


class HandlerTenantVisibleRuns:
    """Pure visibility rule over the tenant tree."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.COMPUTE

    def handle(self, request: ModelVisibleRunsRequest) -> ModelVisibleRunsResult:
        tree = request.tree
        for run in request.runs:
            if not tree.is_subtenant(run.subtenant_id):
                raise ValueError(f"run {run.run_id} names unknown subtenant")
        viewer = request.viewer_tenant_id
        if viewer == tree.root_id():
            return ModelVisibleRunsResult(runs=request.runs)
        if tree.is_subtenant(viewer):
            return ModelVisibleRunsResult(
                runs=tuple(r for r in request.runs if r.subtenant_id == viewer)
            )
        return ModelVisibleRunsResult()
