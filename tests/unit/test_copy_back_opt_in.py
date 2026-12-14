# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27547 AC3: copy-back to local is off unless the user opts in."""

from __future__ import annotations

import pytest

from omnibase_infra.handlers.handler_tenant_copy_back import (
    HandlerTenantCopyBack,
)

handle_copy_back = HandlerTenantCopyBack().handle
from omnibase_infra.models.tenant_tree.model_copy_back_request import (
    ModelCopyBackRequest,
)
from omnibase_infra.models.tenant_tree.model_copy_back_setting import (
    ModelCopyBackSetting,
)

pytestmark = pytest.mark.unit


def test_default_setting_is_off() -> None:
    assert ModelCopyBackSetting().opt_in is False


def test_copy_back_refused_without_opt_in() -> None:
    result = handle_copy_back(
        ModelCopyBackRequest(setting=ModelCopyBackSetting(), run_ids=("r1",))
    )
    assert result.copied_run_ids == ()


def test_copy_back_allowed_after_opt_in() -> None:
    result = handle_copy_back(
        ModelCopyBackRequest(
            setting=ModelCopyBackSetting(opt_in=True), run_ids=("r1", "r2")
        )
    )
    assert result.copied_run_ids == ("r1", "r2")
