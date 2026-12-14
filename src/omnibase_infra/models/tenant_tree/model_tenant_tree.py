# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The tenant tree: one OmniNode tenant, subtenants linked by parent_tenant_id."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, model_validator

from omnibase_infra.models.tenant_tree.model_tenant_tree_node import (
    ModelTenantTreeNode,
)


class ModelTenantTree(BaseModel):
    """Exactly one root tenant; every subtenant's parent_tenant_id names it."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    nodes: tuple[ModelTenantTreeNode, ...]

    @model_validator(mode="after")
    def _validate_tree(self) -> ModelTenantTree:
        ids = [n.tenant_id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("tenant ids must be unique")
        roots = [n for n in self.nodes if n.kind == "tenant"]
        if len(roots) != 1:
            raise ValueError("tenant tree needs exactly one root tenant")
        if roots[0].parent_tenant_id is not None:
            raise ValueError("the root tenant has no parent")
        for node in self.nodes:
            if node.kind == "subtenant" and node.parent_tenant_id != roots[0].tenant_id:
                raise ValueError(
                    f"subtenant {node.tenant_id} must name the root as parent_tenant_id"
                )
        return self

    def root_id(self) -> UUID:
        return next(n.tenant_id for n in self.nodes if n.kind == "tenant")

    def is_subtenant(self, tenant_id: UUID) -> bool:
        return any(
            n.tenant_id == tenant_id and n.kind == "subtenant" for n in self.nodes
        )
