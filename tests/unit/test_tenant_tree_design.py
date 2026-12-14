# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27547 AC1: the design names the tenant tree and the parent link."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from omnibase_infra.models.tenant_tree.model_tenant_tree import ModelTenantTree
from omnibase_infra.models.tenant_tree.model_tenant_tree_node import (
    ModelTenantTreeNode,
)

pytestmark = pytest.mark.unit

DESIGN = Path(__file__).resolve().parents[2] / "docs/design/tenant_tree.md"


def test_design_names_tree_and_parent_link() -> None:
    text = DESIGN.read_text(encoding="utf-8")
    for needle in ("OmniNode tenant", "subtenant", "operator", "parent_tenant_id"):
        assert needle in text, needle


def test_subtenant_without_parent_link_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ModelTenantTree(
            nodes=(
                ModelTenantTreeNode(tenant_id="omninode", kind="tenant"),
                ModelTenantTreeNode(tenant_id="sub-a", kind="subtenant"),
            )
        )


def test_subtenant_with_missing_parent_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ModelTenantTree(
            nodes=(
                ModelTenantTreeNode(tenant_id="omninode", kind="tenant"),
                ModelTenantTreeNode(
                    tenant_id="sub-a", kind="subtenant", parent_tenant_id="nope"
                ),
            )
        )
