# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Copy-back to local copies nothing unless the user opted in."""

from __future__ import annotations

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.tenant_tree.model_copy_back_request import (
    ModelCopyBackRequest,
)
from omnibase_infra.models.tenant_tree.model_copy_back_result import (
    ModelCopyBackResult,
)


class HandlerTenantCopyBack:
    """Pure opt-in gate."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.COMPUTE

    def handle(self, request: ModelCopyBackRequest) -> ModelCopyBackResult:
        if not request.setting.opt_in:
            return ModelCopyBackResult()
        return ModelCopyBackResult(copied_run_ids=request.run_ids)
