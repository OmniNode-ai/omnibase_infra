# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Pattern ingestion orchestrator - declarative workflow coordinator.

Coordinates pattern ingestion workflows:
    1. Receive ingestion command (repos, PRs, quality thresholds)
    2. Dispatch repository scanning and pattern extraction
    3. Run quality scoring and deduplication
    4. Persist patterns in batch
    5. Optionally extract PR intelligence
    6. Emit completion events with aggregated metrics

All workflow logic is 100% driven by contract.yaml.

Archive source: omniarchon/services/intelligence/src/pattern_ingestion
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnibase_core.nodes.node_orchestrator import NodeOrchestrator

if TYPE_CHECKING:
    from omnibase_core.models.container import ModelONEXContainer


class NodePatternIngestionOrchestrator(NodeOrchestrator):
    """Declarative orchestrator for pattern ingestion workflow.

    All behavior is defined in contract.yaml - no custom logic here.
    """

    def __init__(self, container: ModelONEXContainer) -> None:
        """Initialize with container dependency injection."""
        super().__init__(container)


__all__ = ["NodePatternIngestionOrchestrator"]
