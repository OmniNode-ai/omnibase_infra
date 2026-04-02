# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Registry for NodeModelRouterCompute — DI bindings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnibase_infra.nodes.node_model_router_compute.node import (
    NodeModelRouterCompute,
)

if TYPE_CHECKING:
    from omnibase_core.models.container import ModelONEXContainer


class RegistryInfraModelRouterCompute:
    """DI registry for model router compute node."""

    @staticmethod
    def get_node_class() -> type[NodeModelRouterCompute]:
        return NodeModelRouterCompute

    @staticmethod
    def create_node(container: ModelONEXContainer) -> NodeModelRouterCompute:
        return NodeModelRouterCompute(container)


__all__: list[str] = ["RegistryInfraModelRouterCompute"]
