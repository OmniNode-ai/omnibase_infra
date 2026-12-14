# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27547 AC2: a run of subtenant A reads under the OmniNode tenant, not under subtenant B."""

from __future__ import annotations

import pytest

from omnibase_infra.handlers.handler_tenant_visible_runs import (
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


def _tree() -> ModelTenantTree:
    return ModelTenantTree(
        nodes=(
            ModelTenantTreeNode(tenant_id="omninode", kind="tenant"),
            ModelTenantTreeNode(
                tenant_id="sub-a", kind="subtenant", parent_tenant_id="omninode"
            ),
            ModelTenantTreeNode(
                tenant_id="sub-b", kind="subtenant", parent_tenant_id="omninode"
            ),
            ModelTenantTreeNode(
                tenant_id="operator", kind="subtenant", parent_tenant_id="omninode"
            ),
        )
    )


def _runs() -> tuple[ModelTenantRun, ...]:
    return (
        ModelTenantRun(run_id="run-a1", subtenant_id="sub-a", machine_id="mac-1"),
        ModelTenantRun(run_id="run-b1", subtenant_id="sub-b", machine_id="mac-2"),
    )


def _read(viewer: str) -> tuple[str, ...]:
    result = handle_visible_runs(
        ModelVisibleRunsRequest(tree=_tree(), runs=_runs(), viewer_tenant_id=viewer)
    )
    return tuple(r.run_id for r in result.runs)


def test_run_of_subtenant_a_is_visible_under_omninode_tenant() -> None:
    assert "run-a1" in _read("omninode")
    assert "run-b1" in _read("omninode")


def test_run_of_subtenant_a_is_not_visible_under_subtenant_b() -> None:
    assert "run-a1" not in _read("sub-b")
    assert _read("sub-b") == ("run-b1",)


def test_unknown_viewer_sees_nothing() -> None:
    assert _read("stranger") == ()


def test_run_naming_unknown_subtenant_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown"):
        handle_visible_runs(
            ModelVisibleRunsRequest(
                tree=_tree(),
                runs=(
                    ModelTenantRun(run_id="x", subtenant_id="ghost", machine_id="m"),
                ),
                viewer_tenant_id="omninode",
            )
        )
