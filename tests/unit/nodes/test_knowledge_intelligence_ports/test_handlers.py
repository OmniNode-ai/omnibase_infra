# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for ported node handlers."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from omnibase_infra.nodes.node_knowledge_capture_effect.handlers.handler_knowledge_capture import (
    HandlerKnowledgeCapture,
)
from omnibase_infra.nodes.node_model_router_compute.handlers.handler_model_router import (
    HandlerModelRouter,
)


@pytest.mark.unit
class TestHandlerKnowledgeCapture:
    """Tests for HandlerKnowledgeCapture classification helpers."""

    def setup_method(self) -> None:
        self.handler = HandlerKnowledgeCapture(MagicMock())

    def test_classify_severity_critical(self) -> None:
        assert self.handler._classify_severity("fatal crash in module") == "critical"

    def test_classify_severity_high(self) -> None:
        assert self.handler._classify_severity("error: cannot connect") == "high"

    def test_classify_severity_medium(self) -> None:
        assert self.handler._classify_severity("warning: deprecated API") == "medium"

    def test_classify_severity_low(self) -> None:
        assert self.handler._classify_severity("some info message") == "low"

    def test_categorize_error_validation(self) -> None:
        assert (
            self.handler._categorize_error("invalid format for field")
            == "validation_error"
        )

    def test_categorize_error_filesystem(self) -> None:
        assert (
            self.handler._categorize_error("file not found at path")
            == "file_system_error"
        )

    def test_categorize_error_network(self) -> None:
        assert self.handler._categorize_error("connection timeout") == "network_error"

    def test_categorize_error_permission(self) -> None:
        assert (
            self.handler._categorize_error("permission denied access")
            == "permission_error"
        )

    def test_categorize_error_general(self) -> None:
        assert self.handler._categorize_error("something happened") == "general_error"

    def test_determine_focus_area(self) -> None:
        assert self.handler._determine_focus_area("bug_fix") == "maintenance"
        assert self.handler._determine_focus_area("testing") == "quality_assurance"
        assert self.handler._determine_focus_area("unknown") == "general_development"

    def test_score_debug_quality(self) -> None:
        payload = MagicMock()
        payload.error_context = {
            "error_message": "test error",
            "stack_trace": "line 1\nline 2",
            "user_action": "clicked button",
        }
        chain = ("a", "b", "c")
        score = self.handler._score_debug_quality(payload, chain)
        assert 0.0 <= score <= 1.0
        assert score >= 0.6  # Has message, stack, chain, context, user_action, depth>=3


@pytest.mark.unit
class TestHandlerModelRouter:
    """Tests for HandlerModelRouter intent detection."""

    def setup_method(self) -> None:
        self.handler = HandlerModelRouter(MagicMock())

    def test_detect_intent_code(self) -> None:
        payload = MagicMock()
        payload.messages = [MagicMock(content="Write a Python function to sort a list")]
        payload.metadata = {}
        payload.tools = None
        result = self.handler._detect_intent(payload)
        assert result["status"] == "success"
        computed = result["computed_result"]
        assert computed["intent"] == "code_generation"
        assert computed["confidence"] >= 0.7

    def test_detect_intent_from_tools(self) -> None:
        payload = MagicMock()
        payload.messages = [MagicMock(content="Do something")]
        payload.metadata = {}
        payload.tools = [{"type": "function"}]
        result = self.handler._detect_intent(payload)
        assert result["computed_result"]["intent"] == "function_calling"
        assert result["computed_result"]["confidence"] == 1.0

    def test_detect_intent_from_metadata(self) -> None:
        payload = MagicMock()
        payload.messages = []
        payload.metadata = {"intent": "embeddings"}
        payload.tools = None
        result = self.handler._detect_intent(payload)
        assert result["computed_result"]["intent"] == "embeddings"
        assert result["computed_result"]["source"] == "metadata"

    def test_detect_intent_reasoning(self) -> None:
        payload = MagicMock()
        payload.messages = [MagicMock(content="Think step by step about this theorem")]
        payload.metadata = {}
        payload.tools = None
        result = self.handler._detect_intent(payload)
        assert result["computed_result"]["intent"] == "deep_reasoning"

    def test_detect_intent_default_short(self) -> None:
        payload = MagicMock()
        payload.messages = [MagicMock(content="hi")]
        payload.metadata = {}
        payload.tools = None
        result = self.handler._detect_intent(payload)
        assert result["computed_result"]["intent"] == "chat"
        assert result["computed_result"]["source"] == "default_heuristic"

    def test_select_model(self) -> None:
        payload = MagicMock()
        payload.messages = [MagicMock(content="Write code for a web server")]
        payload.metadata = {}
        payload.tools = None
        result = self.handler._select_model(payload)
        assert result["status"] == "success"
        assert "routing_metrics" in result
        assert result["routing_metrics"]["selected_model"] != ""

    def test_route_request(self) -> None:
        payload = MagicMock()
        payload.messages = [MagicMock(content="Explain this system")]
        payload.metadata = {}
        payload.tools = None
        payload.temperature = 0.7
        payload.max_tokens = None
        payload.top_p = 0.95
        result = self.handler._route_request(payload)
        assert result["status"] == "success"
        assert "routing_decision" in result["computed_result"]
        assert "request_params" in result["computed_result"]
