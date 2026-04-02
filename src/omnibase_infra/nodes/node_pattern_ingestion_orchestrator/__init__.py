# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Node Pattern Ingestion Orchestrator — code pattern extraction workflow.

ORCHESTRATOR node that coordinates pattern ingestion: directory scanning,
AST-based pattern extraction, quality scoring, batch database persistence,
and PR intelligence gathering.

Archive source: omniarchon/services/intelligence/src/pattern_ingestion
"""

from omnibase_infra.nodes.node_pattern_ingestion_orchestrator.handlers import (
    HandlerPatternIngestion,
)
from omnibase_infra.nodes.node_pattern_ingestion_orchestrator.node import (
    NodePatternIngestionOrchestrator,
)
from omnibase_infra.nodes.node_pattern_ingestion_orchestrator.registry import (
    RegistryInfraPatternIngestionOrchestrator,
)

__all__: list[str] = [
    "HandlerPatternIngestion",
    "NodePatternIngestionOrchestrator",
    "RegistryInfraPatternIngestionOrchestrator",
]
