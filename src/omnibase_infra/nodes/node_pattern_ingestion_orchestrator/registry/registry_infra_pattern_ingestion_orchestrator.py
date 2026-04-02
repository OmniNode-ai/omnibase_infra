# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Registry for NodePatternIngestionOrchestrator — DI bindings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnibase_infra.nodes.node_pattern_ingestion_orchestrator.node import (
    NodePatternIngestionOrchestrator,
)

if TYPE_CHECKING:
    from omnibase_core.models.container import ModelONEXContainer


class RegistryInfraPatternIngestionOrchestrator:
    """DI registry for pattern ingestion orchestrator node."""

    @staticmethod
    def get_node_class() -> type[NodePatternIngestionOrchestrator]:
        return NodePatternIngestionOrchestrator

    @staticmethod
    def create_node(
        container: ModelONEXContainer,
    ) -> NodePatternIngestionOrchestrator:
        return NodePatternIngestionOrchestrator(container)


__all__: list[str] = ["RegistryInfraPatternIngestionOrchestrator"]
