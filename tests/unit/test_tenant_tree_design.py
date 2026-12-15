# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27547 AC1: the design names the tenant tree and the parent link."""

from __future__ import annotations

from uuid import UUID

import pytest
from pydantic import ValidationError

from omnibase_infra.models import tenant_tree
from omnibase_infra.models.tenant_tree.model_tenant_tree import ModelTenantTree
from omnibase_infra.models.tenant_tree.model_tenant_tree_node import (
    ModelTenantTreeNode,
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


def test_design_names_tree_and_parent_link() -> None:
    text = tenant_tree.__doc__ or ""
    for needle in ("OmniNode tenant", "subtenant", "operator", "parent_tenant_id"):
        assert needle in text, needle


def test_subtenant_without_parent_link_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ModelTenantTree(
            nodes=(
                ModelTenantTreeNode(tenant_id=OMNINODE, kind="tenant"),
                ModelTenantTreeNode(tenant_id=SUB_A, kind="subtenant"),
            )
        )


def test_subtenant_with_missing_parent_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ModelTenantTree(
            nodes=(
                ModelTenantTreeNode(tenant_id=OMNINODE, kind="tenant"),
                ModelTenantTreeNode(
                    tenant_id=SUB_A, kind="subtenant", parent_tenant_id=GHOST
                ),
            )
        )
