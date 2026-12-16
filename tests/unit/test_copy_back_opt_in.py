# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27547 AC3: copy-back to local is off unless the user opts in."""

from __future__ import annotations

from uuid import UUID

import pytest

from omnibase_infra.handlers.tenant_tree_visibility.handler_tenant_copy_back import (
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

OMNINODE = UUID("00000000-0000-0000-0000-000000000001")
SUB_A = UUID("00000000-0000-0000-0000-00000000000a")
SUB_B = UUID("00000000-0000-0000-0000-00000000000b")
OPERATOR = UUID("00000000-0000-0000-0000-0000000000f0")
GHOST = UUID("00000000-0000-0000-0000-0000000000ff")
RUN_A1 = UUID("00000000-0000-0000-0000-0000000000a1")
RUN_B1 = UUID("00000000-0000-0000-0000-0000000000b1")
MAC_1 = UUID("00000000-0000-0000-0000-000000000c01")
MAC_2 = UUID("00000000-0000-0000-0000-000000000c02")


def test_default_setting_is_off() -> None:
    assert ModelCopyBackSetting().opt_in is False


def test_copy_back_refused_without_opt_in() -> None:
    result = handle_copy_back(
        ModelCopyBackRequest(setting=ModelCopyBackSetting(), run_ids=(RUN_A1,))
    )
    assert result.copied_run_ids == ()


def test_copy_back_allowed_after_opt_in() -> None:
    result = handle_copy_back(
        ModelCopyBackRequest(
            setting=ModelCopyBackSetting(opt_in=True), run_ids=(RUN_A1, RUN_B1)
        )
    )
    assert result.copied_run_ids == (RUN_A1, RUN_B1)
