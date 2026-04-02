# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for model router compute models."""

from __future__ import annotations

import pytest

from omnibase_infra.nodes.node_model_router_compute.models.enum_intent_type import (
    EnumIntentType,
)
from omnibase_infra.nodes.node_model_router_compute.models.model_router_request import (
    ModelChatMessage,
    ModelRouterRequest,
)
from omnibase_infra.nodes.node_model_router_compute.models.model_router_response import (
    ModelRouterResponse,
    ModelRoutingMetrics,
)


@pytest.mark.unit
class TestEnumIntentType:
    """Tests for EnumIntentType."""

    def test_all_intent_values(self) -> None:
        assert EnumIntentType.CODE_GENERATION.value == "code_generation"
        assert EnumIntentType.FUNCTION_CALLING.value == "function_calling"
        assert EnumIntentType.VISION.value == "vision"
        assert EnumIntentType.DEEP_REASONING.value == "deep_reasoning"
        assert EnumIntentType.DOCUMENTATION.value == "documentation"
        assert EnumIntentType.CHAT.value == "chat"
        assert EnumIntentType.EMBEDDINGS.value == "embeddings"
        assert EnumIntentType.UNKNOWN.value == "unknown"

    def test_is_str_enum(self) -> None:
        assert isinstance(EnumIntentType.CHAT, str)
        assert EnumIntentType.CHAT == "chat"


@pytest.mark.unit
class TestModelRouterRequest:
    """Tests for ModelRouterRequest."""

    def test_basic_request(self) -> None:
        req = ModelRouterRequest(
            operation="router.detect_intent",
            messages=(
                ModelChatMessage(role="user", content="Write a Python function"),
            ),
        )
        assert req.operation == "router.detect_intent"
        assert len(req.messages) == 1
        assert req.model == "auto"
        assert req.temperature == 0.7

    def test_with_tools(self) -> None:
        req = ModelRouterRequest(
            operation="router.route_request",
            messages=(ModelChatMessage(role="user", content="Call the search tool"),),
            tools=({"type": "function", "function": {"name": "search"}},),
        )
        assert req.tools is not None
        assert len(req.tools) == 1

    def test_frozen(self) -> None:
        req = ModelRouterRequest(operation="router.detect_intent")
        with pytest.raises(Exception):
            req.operation = "other"  # type: ignore[misc]


@pytest.mark.unit
class TestModelRoutingMetrics:
    """Tests for ModelRoutingMetrics."""

    def test_basic_metrics(self) -> None:
        metrics = ModelRoutingMetrics(
            detected_intent="code_generation",
            selected_endpoint="http://localhost:8000",
            selected_model="qwen3-coder-30b",
            confidence=0.85,
        )
        assert metrics.detected_intent == "code_generation"
        assert metrics.confidence == 0.85
        assert metrics.used_intent_default is False
        assert metrics.has_endpoint_fallback is False

    def test_with_fallback(self) -> None:
        metrics = ModelRoutingMetrics(
            detected_intent="deep_reasoning",
            selected_endpoint="http://192.168.86.200:8101",
            selected_model="deepseek-r1-32b",
            confidence=0.9,
            has_endpoint_fallback=True,
        )
        assert metrics.has_endpoint_fallback is True


@pytest.mark.unit
class TestModelRouterResponse:
    """Tests for ModelRouterResponse."""

    def test_success_response(self) -> None:
        resp = ModelRouterResponse(
            status="success",
            message="Intent detected: code_generation",
            computed_result={"intent": "code_generation", "confidence": 0.9},
        )
        assert resp.status == "success"
        assert resp.routing_metrics is None

    def test_with_routing_metrics(self) -> None:
        metrics = ModelRoutingMetrics(
            detected_intent="chat",
            selected_endpoint="http://localhost:8001",
            selected_model="qwen3-14b",
            confidence=0.5,
        )
        resp = ModelRouterResponse(
            status="success",
            message="Model selected",
            routing_metrics=metrics,
        )
        assert resp.routing_metrics is not None
        assert resp.routing_metrics.selected_model == "qwen3-14b"
