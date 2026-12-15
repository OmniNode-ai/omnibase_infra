# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27547: visibility and copy-back compose over one tenant tree."""

from __future__ import annotations

from uuid import UUID

import pytest

from omnibase_infra.handlers.tenant_tree_visibility.handler_tenant_copy_back import (
    HandlerTenantCopyBack,
)
from omnibase_infra.handlers.tenant_tree_visibility.handler_tenant_visible_runs import (
    HandlerTenantVisibleRuns,
)
from omnibase_infra.models.tenant_tree.model_copy_back_request import (
    ModelCopyBackRequest,
)
from omnibase_infra.models.tenant_tree.model_copy_back_setting import (
    ModelCopyBackSetting,
)
from omnibase_infra.models.tenant_tree.model_tenant_run import ModelTenantRun
from omnibase_infra.models.tenant_tree.model_tenant_tree import ModelTenantTree
from omnibase_infra.models.tenant_tree.model_tenant_tree_node import (
    ModelTenantTreeNode,
)
from omnibase_infra.models.tenant_tree.model_visible_runs_request import (
    ModelVisibleRunsRequest,
)

ROOT = UUID("00000000-0000-0000-0000-000000000001")
SUB_A = UUID("00000000-0000-0000-0000-00000000000a")
SUB_B = UUID("00000000-0000-0000-0000-00000000000b")
RUN_A = UUID("00000000-0000-0000-0000-0000000000a1")
RUN_B = UUID("00000000-0000-0000-0000-0000000000b1")
MACHINE = UUID("00000000-0000-0000-0000-000000000c01")


@pytest.mark.integration
def test_visible_runs_feed_copy_back_only_after_opt_in() -> None:
    tree = ModelTenantTree(
        nodes=(
            ModelTenantTreeNode(tenant_id=ROOT, kind="tenant"),
            ModelTenantTreeNode(
                tenant_id=SUB_A, kind="subtenant", parent_tenant_id=ROOT
            ),
            ModelTenantTreeNode(
                tenant_id=SUB_B, kind="subtenant", parent_tenant_id=ROOT
            ),
        )
    )
    runs = (
        ModelTenantRun(run_id=RUN_A, subtenant_id=SUB_A, machine_id=MACHINE),
        ModelTenantRun(run_id=RUN_B, subtenant_id=SUB_B, machine_id=MACHINE),
    )
    visible = HandlerTenantVisibleRuns().handle(
        ModelVisibleRunsRequest(tree=tree, runs=runs, viewer_tenant_id=SUB_A)
    )
    ids = tuple(r.run_id for r in visible.runs)
    assert ids == (RUN_A,)

    copy = HandlerTenantCopyBack()
    off = copy.handle(ModelCopyBackRequest(setting=ModelCopyBackSetting(), run_ids=ids))
    on = copy.handle(
        ModelCopyBackRequest(setting=ModelCopyBackSetting(opt_in=True), run_ids=ids)
    )
    assert off.copied_run_ids == ()
    assert on.copied_run_ids == ids
