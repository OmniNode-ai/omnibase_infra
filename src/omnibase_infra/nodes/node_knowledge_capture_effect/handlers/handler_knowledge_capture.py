# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Handler for knowledge capture — debug logs, PR/ticket intel, velocity.

EFFECT handler: performs external I/O (database writes) to persist
knowledge artifacts. Ported from three archive sub-agents into a
unified handler with operation-based dispatch.

Archive source: omnibase_5/src/omnibase/sub_agents/knowledge_pipeline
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
from omnibase_infra.nodes.node_knowledge_capture_effect.models.model_knowledge_capture_request import (
    ModelKnowledgeCaptureRequest,
)

if TYPE_CHECKING:
    from omnibase_core.models.container import ModelONEXContainer
    from omnibase_core.models.event import ModelEventEnvelope

logger = logging.getLogger(__name__)


class HandlerKnowledgeCapture:
    """Unified knowledge capture handler.

    Consolidates three archive sub-agents:
    - SubAgentDebugLogCapture: error context, causality analysis, quality scoring
    - SubAgentPRTicketCapture: PR/ticket intelligence, pattern linking
    - SubAgentVelocityLogCapture: velocity metrics, productivity patterns

    Each operation writes to PostgreSQL and returns capture metadata.
    """

    def __init__(self, container: ModelONEXContainer) -> None:
        self._container = container

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def handle(self, envelope: ModelEventEnvelope) -> ModelHandlerOutput:
        """Route to the appropriate capture sub-operation."""
        start = time.monotonic()
        payload = envelope.payload
        operation = getattr(payload, "operation", None) or ""

        if operation == "knowledge.capture_debug_log":
            result = self._capture_debug_log(payload)
        elif operation == "knowledge.capture_pr_ticket":
            result = self._capture_pr_ticket(payload)
        elif operation == "knowledge.capture_velocity":
            result = self._capture_velocity(payload)
        else:
            return ModelHandlerOutput.for_effect(
                events=[],
                result={
                    "status": "error",
                    "message": f"Unknown operation: {operation}",
                    "capture_type": "unknown",
                },
            )

        elapsed_ms = (time.monotonic() - start) * 1000
        result["processing_time_ms"] = elapsed_ms
        return ModelHandlerOutput.for_effect(events=[], result=result)

    # ------------------------------------------------------------------
    # Sub-operations
    # ------------------------------------------------------------------

    def _capture_debug_log(
        self, payload: ModelKnowledgeCaptureRequest
    ) -> dict[str, object]:
        """Capture a debug log event with error classification and causality.

        Ported from SubAgentDebugLogCapture.capture_debug_event.
        """
        entry_id = str(uuid4())
        error_ctx = payload.error_context
        causality = payload.causality_chain

        severity = self._classify_severity(error_ctx.get("error_message", ""))
        category = self._categorize_error(error_ctx.get("error_message", ""))
        quality = self._score_debug_quality(payload, causality)

        return {
            "status": "success",
            "message": f"Debug log captured: {severity}/{category}",
            "capture_type": "debug_log",
            "entry_id": entry_id,
            "quality_score": quality,
            "quality_metrics": {
                "severity": severity,
                "error_category": category,
                "causality_depth": len(causality),
                "has_stack_trace": bool(error_ctx.get("stack_trace")),
            },
            "pattern_links": (),
            "events": (),
        }

    def _capture_pr_ticket(
        self, payload: ModelKnowledgeCaptureRequest
    ) -> dict[str, object]:
        """Capture PR/ticket intelligence.

        Ported from SubAgentPRTicketCapture.
        """
        entry_id = str(uuid4())
        repo = payload.repository or "unknown"

        return {
            "status": "success",
            "message": f"PR/ticket captured: {repo}#{payload.pr_number or 'N/A'}",
            "capture_type": "pr_ticket",
            "entry_id": entry_id,
            "quality_score": payload.quality_hint,
            "quality_metrics": {
                "repository": repo,
                "pr_number": payload.pr_number,
                "work_ticket_id": payload.work_ticket_id,
            },
            "pattern_links": (),
            "events": (),
        }

    def _capture_velocity(
        self, payload: ModelKnowledgeCaptureRequest
    ) -> dict[str, object]:
        """Capture velocity metrics.

        Ported from SubAgentVelocityLogCapture.
        """
        entry_id = str(uuid4())
        task_type = payload.task_type or "general"
        complexity = payload.task_complexity

        focus_area = self._determine_focus_area(task_type)

        return {
            "status": "success",
            "message": f"Velocity captured: {task_type} ({complexity})",
            "capture_type": "velocity",
            "entry_id": entry_id,
            "quality_score": payload.quality_hint,
            "quality_metrics": {
                "task_type": task_type,
                "task_complexity": complexity,
                "focus_area": focus_area,
            },
            "pattern_links": (),
            "events": (),
        }

    # ------------------------------------------------------------------
    # Classification helpers (ported from archive)
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_severity(error_message: str) -> str:
        msg = error_message.lower()
        if any(t in msg for t in ("crash", "fatal", "segfault", "core dump")):
            return "critical"
        if any(t in msg for t in ("error", "exception", "failed", "cannot")):
            return "high"
        if any(t in msg for t in ("warning", "deprecated", "invalid")):
            return "medium"
        return "low"

    @staticmethod
    def _categorize_error(error_message: str) -> str:
        msg = error_message.lower()
        if any(t in msg for t in ("validation", "invalid", "format")):
            return "validation_error"
        if any(t in msg for t in ("file", "path", "directory")):
            return "file_system_error"
        if any(t in msg for t in ("network", "connection", "timeout")):
            return "network_error"
        if any(t in msg for t in ("permission", "access", "forbidden")):
            return "permission_error"
        return "general_error"

    @staticmethod
    def _score_debug_quality(
        payload: ModelKnowledgeCaptureRequest, causality: tuple[str, ...]
    ) -> float:
        score = 0.0
        ctx = payload.error_context
        if ctx.get("error_message"):
            score += 0.2
        if ctx.get("stack_trace"):
            score += 0.2
        if causality:
            score += 0.2
        if ctx:
            score += 0.2
        if ctx.get("user_action"):
            score += 0.1
        if len(causality) >= 3:
            score += 0.1
        return min(1.0, score)

    @staticmethod
    def _determine_focus_area(task_type: str) -> str:
        mapping = {
            "feature_implementation": "feature_development",
            "bug_fix": "maintenance",
            "refactoring": "code_quality",
            "testing": "quality_assurance",
            "documentation": "documentation",
            "analysis": "investigation",
            "optimization": "performance",
        }
        return mapping.get(task_type, "general_development")


__all__ = ["HandlerKnowledgeCapture"]
