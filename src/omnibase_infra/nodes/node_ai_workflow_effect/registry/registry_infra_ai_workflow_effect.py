# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Registry for NodeAiWorkflowEffect — DI bindings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnibase_infra.nodes.node_ai_workflow_effect.node import (
    NodeAiWorkflowEffect,
)

if TYPE_CHECKING:
    from omnibase_core.models.container import ModelONEXContainer


class RegistryInfraAiWorkflowEffect:
    """DI registry for AI workflow effect node."""

    @staticmethod
    def get_node_class() -> type[NodeAiWorkflowEffect]:
        return NodeAiWorkflowEffect

    @staticmethod
    def create_node(container: ModelONEXContainer) -> NodeAiWorkflowEffect:
        return NodeAiWorkflowEffect(container)


__all__: list[str] = ["RegistryInfraAiWorkflowEffect"]
