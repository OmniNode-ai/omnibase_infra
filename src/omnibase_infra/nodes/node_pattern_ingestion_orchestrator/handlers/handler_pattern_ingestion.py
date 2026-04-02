# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Handler for pattern ingestion orchestration.

ORCHESTRATOR handler: coordinates pattern extraction, quality scoring,
batch persistence, and PR intelligence workflows. Emits events for
downstream consumers.

Archive source: omniarchon/services/intelligence/src/pattern_ingestion
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING
from uuid import uuid4

from omnibase_core.models.dispatch import ModelHandlerOutput
from omnibase_infra.enums import (
    EnumHandlerType,
    EnumHandlerTypeCategory,
)
from omnibase_infra.nodes.node_pattern_ingestion_orchestrator.models.model_pattern_ingestion_command import (
    ModelPatternIngestionCommand,
)

if TYPE_CHECKING:
    from omnibase_core.models.container import ModelONEXContainer
    from omnibase_core.models.event import ModelEventEnvelope

logger = logging.getLogger(__name__)


class HandlerPatternIngestion:
    """Orchestrator handler for pattern ingestion workflows.

    Coordinates three workflows ported from the archive:
    - IngestionPipeline: directory scanning, pattern extraction, quality scoring
    - BatchProcessor: parallel repository processing with semaphore control
    - PRIntelligenceExtractor: PR review analysis and pattern mention correlation

    As an orchestrator handler, this emits events but does not return result.
    """

    def __init__(self, container: ModelONEXContainer) -> None:
        self._container = container

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.NONDETERMINISTIC_COMPUTE

    async def handle(self, envelope: ModelEventEnvelope) -> ModelHandlerOutput:
        """Route to the appropriate orchestration sub-operation."""
        start = time.monotonic()
        payload = envelope.payload
        operation = getattr(payload, "operation", None) or ""

        if operation == "ingestion.ingest_repositories":
            events = self._orchestrate_repository_ingestion(payload)
        elif operation == "ingestion.analyze_prs":
            events = self._orchestrate_pr_analysis(payload)
        elif operation == "ingestion.ingest_combined":
            events = self._orchestrate_combined(payload)
        else:
            return ModelHandlerOutput.for_orchestrator(
                events=[
                    {
                        "event_type": "ingestion.error",
                        "message": f"Unknown operation: {operation}",
                    }
                ],
            )

        elapsed_ms = (time.monotonic() - start) * 1000
        # Append a completion event with timing
        events.append(
            {
                "event_type": "ingestion.completed",
                "processing_time_ms": elapsed_ms,
                "operation": operation,
            }
        )
        return ModelHandlerOutput.for_orchestrator(events=events)

    # ------------------------------------------------------------------
    # Sub-operations
    # ------------------------------------------------------------------

    def _orchestrate_repository_ingestion(
        self,
        payload: ModelPatternIngestionCommand,
    ) -> list[dict[str, object]]:
        """Orchestrate repository pattern ingestion.

        Ported from IngestionPipeline + BatchProcessor.
        In the ONEX model, this emits events that downstream EFFECT nodes
        will use to perform actual file scanning and database writes.
        """
        correlation_id = str(uuid4())

        events: list[dict[str, object]] = []

        # Emit a scan command for each repository
        for repo_path in payload.repositories:
            events.append(
                {
                    "event_type": "ingestion.scan_repository",
                    "correlation_id": correlation_id,
                    "repository_path": repo_path,
                    "min_quality": payload.min_quality,
                    "batch_size": payload.batch_size,
                    "max_concurrent": payload.max_concurrent,
                    "file_pattern": payload.file_pattern,
                    "recursive": payload.recursive,
                }
            )

        # Emit batch status event
        events.append(
            {
                "event_type": "ingestion.batch_dispatched",
                "correlation_id": correlation_id,
                "repository_count": len(payload.repositories),
                "min_quality": payload.min_quality,
                "batch_size": payload.batch_size,
            }
        )

        return events

    def _orchestrate_pr_analysis(
        self,
        payload: ModelPatternIngestionCommand,
    ) -> list[dict[str, object]]:
        """Orchestrate PR intelligence extraction.

        Ported from PRIntelligenceExtractor + BatchProcessor.process_prs.
        """
        correlation_id = str(uuid4())

        events: list[dict[str, object]] = []

        for pr_ref in payload.prs:
            events.append(
                {
                    "event_type": "ingestion.analyze_pr",
                    "correlation_id": correlation_id,
                    "repository": pr_ref.repository,
                    "pr_number": pr_ref.pr_number,
                    "min_confidence": payload.min_confidence,
                }
            )

        events.append(
            {
                "event_type": "ingestion.pr_batch_dispatched",
                "correlation_id": correlation_id,
                "pr_count": len(payload.prs),
                "min_confidence": payload.min_confidence,
            }
        )

        return events

    def _orchestrate_combined(
        self,
        payload: ModelPatternIngestionCommand,
    ) -> list[dict[str, object]]:
        """Orchestrate combined repository ingestion + PR analysis."""
        events: list[dict[str, object]] = []
        events.extend(self._orchestrate_repository_ingestion(payload))
        events.extend(self._orchestrate_pr_analysis(payload))
        return events


__all__ = ["HandlerPatternIngestion"]
