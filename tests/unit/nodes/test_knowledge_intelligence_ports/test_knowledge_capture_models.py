# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for knowledge capture effect models."""

from __future__ import annotations

from uuid import UUID

import pytest

from omnibase_infra.nodes.node_knowledge_capture_effect.models.model_knowledge_capture_request import (
    ModelKnowledgeCaptureRequest,
)
from omnibase_infra.nodes.node_knowledge_capture_effect.models.model_knowledge_capture_result import (
    ModelKnowledgeCaptureResult,
)


@pytest.mark.unit
class TestModelKnowledgeCaptureRequest:
    """Tests for ModelKnowledgeCaptureRequest."""

    def test_debug_log_request(self) -> None:
        req = ModelKnowledgeCaptureRequest(
            operation="knowledge.capture_debug_log",
            capture_type="debug_log",
            session_id=UUID("00000000-0000-0000-0000-000000000001"),
            event_type="hook_error",
            tool_name="Bash",
            error_context={"error_message": "Command failed"},
            causality_chain=("user_action", "tool_call", "error"),
        )
        assert req.capture_type == "debug_log"
        assert req.session_id == UUID("00000000-0000-0000-0000-000000000001")
        assert len(req.causality_chain) == 3

    def test_pr_ticket_request(self) -> None:
        req = ModelKnowledgeCaptureRequest(
            operation="knowledge.capture_pr_ticket",
            capture_type="pr_ticket",
            session_id=UUID("00000000-0000-0000-0000-000000000002"),
            repository="OmniNode-ai/omnibase_infra",
            pr_number=42,
            work_ticket_id="OMN-1234",
        )
        assert req.capture_type == "pr_ticket"
        assert req.pr_number == 42

    def test_velocity_request(self) -> None:
        req = ModelKnowledgeCaptureRequest(
            operation="knowledge.capture_velocity",
            capture_type="velocity",
            session_id=UUID("00000000-0000-0000-0000-000000000003"),
            task_type="bug_fix",
            task_complexity="high",
        )
        assert req.capture_type == "velocity"
        assert req.task_complexity == "high"

    def test_quality_hint_bounds(self) -> None:
        req = ModelKnowledgeCaptureRequest(
            operation="knowledge.capture_debug_log",
            capture_type="debug_log",
            session_id=UUID("00000000-0000-0000-0000-000000000004"),
            quality_hint=0.0,
        )
        assert req.quality_hint == 0.0

        with pytest.raises(Exception):
            ModelKnowledgeCaptureRequest(
                operation="knowledge.capture_debug_log",
                capture_type="debug_log",
                session_id=UUID("00000000-0000-0000-0000-000000000004"),
                quality_hint=1.5,
            )

    def test_frozen(self) -> None:
        req = ModelKnowledgeCaptureRequest(
            operation="knowledge.capture_debug_log",
            capture_type="debug_log",
            session_id=UUID("00000000-0000-0000-0000-000000000004"),
        )
        with pytest.raises(Exception):
            req.session_id = "other"  # type: ignore[misc]


@pytest.mark.unit
class TestModelKnowledgeCaptureResult:
    """Tests for ModelKnowledgeCaptureResult."""

    def test_success_result(self) -> None:
        result = ModelKnowledgeCaptureResult(
            status="success",
            message="Debug log captured",
            capture_type="debug_log",
            entry_id="abc-123",
            quality_score=0.8,
            processing_time_ms=12.5,
        )
        assert result.status == "success"
        assert result.entry_id == "abc-123"
        assert result.quality_score == 0.8

    def test_defaults(self) -> None:
        result = ModelKnowledgeCaptureResult(
            status="success",
            capture_type="velocity",
        )
        assert result.entry_id is None
        assert result.quality_score == 0.0
        assert result.pattern_links == ()
        assert result.events == ()
