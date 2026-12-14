# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Copy-back to local copies nothing unless the user opted in."""

from __future__ import annotations

from omnibase_infra.models.tenant_tree.model_copy_back_request import (
    ModelCopyBackRequest,
)
from omnibase_infra.models.tenant_tree.model_copy_back_result import (
    ModelCopyBackResult,
)


class HandlerTenantCopyBack:
    """Pure opt-in gate."""

    def handle(self, request: ModelCopyBackRequest) -> ModelCopyBackResult:
        if not request.setting.opt_in:
            return ModelCopyBackResult()
        return ModelCopyBackResult(copied_run_ids=request.run_ids)
