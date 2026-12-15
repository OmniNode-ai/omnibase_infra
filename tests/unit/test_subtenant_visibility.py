# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27547 AC2: a run of subtenant A reads under the OmniNode tenant, not under subtenant B."""

from __future__ import annotations

from uuid import UUID

import pytest

from omnibase_infra.handlers.tenant_tree_visibility.handler_tenant_visible_runs import (
    HandlerTenantVisibleRuns,
)

handle_visible_runs = HandlerTenantVisibleRuns().handle
from omnibase_infra.models.tenant_tree.model_tenant_run import ModelTenantRun
from omnibase_infra.models.tenant_tree.model_tenant_tree import ModelTenantTree
from omnibase_infra.models.tenant_tree.model_tenant_tree_node import (
    ModelTenantTreeNode,
)
from omnibase_infra.models.tenant_tree.model_visible_runs_request import (
    ModelVisibleRunsRequest,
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


def _tree() -> ModelTenantTree:
    return ModelTenantTree(
        nodes=(
            ModelTenantTreeNode(tenant_id=OMNINODE, kind="tenant"),
            ModelTenantTreeNode(
                tenant_id=SUB_A, kind="subtenant", parent_tenant_id=OMNINODE
            ),
            ModelTenantTreeNode(
                tenant_id=SUB_B, kind="subtenant", parent_tenant_id=OMNINODE
            ),
            ModelTenantTreeNode(
                tenant_id=OPERATOR, kind="subtenant", parent_tenant_id=OMNINODE
            ),
        )
    )


def _runs() -> tuple[ModelTenantRun, ...]:
    return (
        ModelTenantRun(run_id=RUN_A1, subtenant_id=SUB_A, machine_id=MAC_1),
        ModelTenantRun(run_id=RUN_B1, subtenant_id=SUB_B, machine_id=MAC_2),
    )


def _read(viewer: str) -> tuple[UUID, ...]:
    result = handle_visible_runs(
        ModelVisibleRunsRequest(tree=_tree(), runs=_runs(), viewer_tenant_id=viewer)
    )
    return tuple(r.run_id for r in result.runs)


def test_run_of_subtenant_a_is_visible_under_omninode_tenant() -> None:
    assert RUN_A1 in _read(OMNINODE)
    assert RUN_B1 in _read(OMNINODE)


def test_run_of_subtenant_a_is_not_visible_under_subtenant_b() -> None:
    assert RUN_A1 not in _read(SUB_B)
    assert _read(SUB_B) == (RUN_B1,)


def test_unknown_viewer_sees_nothing() -> None:
    assert _read(GHOST) == ()


def test_run_naming_unknown_subtenant_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown"):
        handle_visible_runs(
            ModelVisibleRunsRequest(
                tree=_tree(),
                runs=(
                    ModelTenantRun(run_id=RUN_A1, subtenant_id=GHOST, machine_id=MAC_1),
                ),
                viewer_tenant_id=OMNINODE,
            )
        )
