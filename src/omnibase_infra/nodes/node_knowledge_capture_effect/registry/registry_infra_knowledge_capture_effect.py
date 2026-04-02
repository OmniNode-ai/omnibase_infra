# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Registry for NodeKnowledgeCaptureEffect — DI bindings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnibase_infra.nodes.node_knowledge_capture_effect.node import (
    NodeKnowledgeCaptureEffect,
)

if TYPE_CHECKING:
    from omnibase_core.models.container import ModelONEXContainer


class RegistryInfraKnowledgeCaptureEffect:
    """DI registry for knowledge capture effect node."""

    @staticmethod
    def get_node_class() -> type[NodeKnowledgeCaptureEffect]:
        return NodeKnowledgeCaptureEffect

    @staticmethod
    def create_node(container: ModelONEXContainer) -> NodeKnowledgeCaptureEffect:
        return NodeKnowledgeCaptureEffect(container)


__all__: list[str] = ["RegistryInfraKnowledgeCaptureEffect"]
