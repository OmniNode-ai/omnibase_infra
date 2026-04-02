# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Handler for model router — intent detection and endpoint selection.

Pure COMPUTE handler: analyzes chat messages, detects intent via pattern
matching, and selects the appropriate LLM endpoint. No external I/O.

Endpoint URLs are read from env vars (LLM_CODER_URL, LLM_CODER_FAST_URL,
LLM_EMBEDDING_URL, LLM_DEEPSEEK_R1_URL) so they stay in sync with the
infrastructure topology documented in ~/.claude/CLAUDE.md.

Archive source: omninode_bridge/src/omninode_bridge/nodes/model_router_compute
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING

from omnibase_core.models.dispatch import ModelHandlerOutput
from omnibase_infra.enums import (
    EnumHandlerType,
    EnumHandlerTypeCategory,
)
from omnibase_infra.nodes.node_model_router_compute.models.enum_intent_type import (
    EnumIntentType,
)
from omnibase_infra.nodes.node_model_router_compute.models.model_router_request import (
    ModelRouterRequest,
)

if TYPE_CHECKING:
    from omnibase_core.models.container import ModelONEXContainer
    from omnibase_core.models.event import ModelEventEnvelope

logger = logging.getLogger(__name__)

# Pattern lists for intent detection (ported from archive node.py)
_CODE_PATTERNS = (
    "generate",
    "write",
    "create",
    "implement",
    "build",
    "function",
    "class",
    "method",
    "code",
    "api",
    "def ",
    "class ",
    "function ",
    "import ",
)
_FUNCTION_PATTERNS = ("call", "invoke", "execute", "tool", "function calling")
_VISION_PATTERNS = (
    "image",
    "screenshot",
    "photo",
    "picture",
    "visual",
    "analyze image",
    "describe image",
)
_REASONING_PATTERNS = (
    "think",
    "reason",
    "complex",
    "step by step",
    "chain of thought",
    "prove",
    "theorem",
)
_DOCS_PATTERNS = (
    "document",
    "readme",
    "guide",
    "prd",
    "documentation",
    "explain system",
)
_EMBEDDINGS_PATTERNS = ("embed", "embedding", "vector", "semantic search")


def _build_endpoint_map() -> dict[str, dict[str, str | None]]:
    """Build intent-to-endpoint map from env vars with sensible defaults."""
    coder_url = os.environ.get("LLM_CODER_URL", "http://192.168.86.201:8000")
    fast_url = os.environ.get("LLM_CODER_FAST_URL", "http://192.168.86.201:8001")
    embedding_url = os.environ.get("LLM_EMBEDDING_URL", "http://192.168.86.200:8100")
    reasoning_url = os.environ.get("LLM_DEEPSEEK_R1_URL", "http://192.168.86.200:8101")

    return {
        EnumIntentType.CODE_GENERATION.value: {
            "url": coder_url,
            "model": "qwen3-coder-30b",
            "fallback": None,
        },
        EnumIntentType.FUNCTION_CALLING.value: {
            "url": fast_url,
            "model": "qwen3-14b",
            "fallback": None,
        },
        EnumIntentType.VISION.value: {
            "url": coder_url,
            "model": "qwen3-coder-30b",
            "fallback": None,
        },
        EnumIntentType.DEEP_REASONING.value: {
            "url": reasoning_url,
            "model": "deepseek-r1-32b",
            "fallback": embedding_url,
        },
        EnumIntentType.DOCUMENTATION.value: {
            "url": coder_url,
            "model": "qwen3-coder-30b",
            "fallback": None,
        },
        EnumIntentType.CHAT.value: {
            "url": fast_url,
            "model": "qwen3-14b",
            "fallback": None,
        },
        EnumIntentType.EMBEDDINGS.value: {
            "url": embedding_url,
            "model": "qwen3-embedding-8b",
            "fallback": None,
        },
    }


class HandlerModelRouter:
    """Pure compute handler for LLM request routing.

    Intent detection uses keyword pattern matching (no external calls).
    Endpoint selection maps intents to LLM server URLs read from env.
    """

    def __init__(self, container: ModelONEXContainer) -> None:
        self._container = container

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.COMPUTE

    async def handle(self, envelope: ModelEventEnvelope) -> ModelHandlerOutput:
        """Route to the appropriate compute sub-operation."""
        start = time.monotonic()
        payload = envelope.payload
        operation = getattr(payload, "operation", None) or ""

        if operation == "router.detect_intent":
            result = self._detect_intent(payload)
        elif operation == "router.select_model":
            result = self._select_model(payload)
        elif operation == "router.route_request":
            result = self._route_request(payload)
        else:
            return ModelHandlerOutput.for_compute(
                result={
                    "status": "error",
                    "message": f"Unknown operation: {operation}",
                },
            )

        elapsed_ms = (time.monotonic() - start) * 1000
        result["computation_time_ms"] = elapsed_ms
        return ModelHandlerOutput.for_compute(result=result)

    # ------------------------------------------------------------------
    # Sub-operations
    # ------------------------------------------------------------------

    def _detect_intent(self, payload: ModelRouterRequest) -> dict[str, object]:
        """Detect intent from chat messages via keyword pattern matching."""
        text = " ".join(m.content.lower() for m in payload.messages)

        # Check explicit intent in metadata
        meta = payload.metadata
        if "intent" in meta:
            explicit = meta["intent"]
            valid_values = {e.value for e in EnumIntentType}
            if explicit in valid_values:
                return {
                    "status": "success",
                    "message": f"Intent from metadata: {explicit}",
                    "computed_result": {
                        "intent": explicit,
                        "confidence": 1.0,
                        "source": "metadata",
                    },
                }

        # Check for tools (implies function calling)
        if payload.tools:
            return {
                "status": "success",
                "message": "Intent: function_calling (tools present)",
                "computed_result": {
                    "intent": EnumIntentType.FUNCTION_CALLING.value,
                    "confidence": 1.0,
                    "source": "tools",
                },
            }

        # Pattern matching
        intent_scores: dict[str, int] = {}
        pattern_groups = (
            (_CODE_PATTERNS, EnumIntentType.CODE_GENERATION.value),
            (_FUNCTION_PATTERNS, EnumIntentType.FUNCTION_CALLING.value),
            (_VISION_PATTERNS, EnumIntentType.VISION.value),
            (_REASONING_PATTERNS, EnumIntentType.DEEP_REASONING.value),
            (_DOCS_PATTERNS, EnumIntentType.DOCUMENTATION.value),
            (_EMBEDDINGS_PATTERNS, EnumIntentType.EMBEDDINGS.value),
        )
        for patterns, intent_val in pattern_groups:
            for pattern in patterns:
                if pattern in text:
                    intent_scores[intent_val] = intent_scores.get(intent_val, 0) + 1

        if intent_scores:
            best = max(intent_scores, key=lambda k: intent_scores[k])
            confidence = min(1.0, 0.7 + intent_scores[best] * 0.15)
            return {
                "status": "success",
                "message": f"Intent detected: {best}",
                "computed_result": {
                    "intent": best,
                    "confidence": confidence,
                    "source": "pattern_matching",
                    "scores": intent_scores,
                },
            }

        # Default heuristic
        intent = (
            EnumIntentType.CHAT.value
            if len(text) < 100
            else EnumIntentType.DOCUMENTATION.value
        )
        return {
            "status": "success",
            "message": f"Intent (default): {intent}",
            "computed_result": {
                "intent": intent,
                "confidence": 0.5,
                "source": "default_heuristic",
            },
        }

    def _select_model(self, payload: ModelRouterRequest) -> dict[str, object]:
        """Select model endpoint based on detected intent."""
        intent_result = self._detect_intent(payload)
        computed = intent_result.get("computed_result", {})
        intent = computed.get("intent", EnumIntentType.CHAT.value)
        confidence = computed.get("confidence", 0.5)

        endpoint_map = _build_endpoint_map()
        intent_recognized = intent in endpoint_map
        selected = endpoint_map.get(intent, endpoint_map[EnumIntentType.CHAT.value])

        return {
            "status": "success",
            "message": f"Model selected: {selected['model']}",
            "routing_metrics": {
                "detected_intent": intent,
                "selected_endpoint": selected["url"] or "",
                "selected_model": selected["model"] or "",
                "confidence": confidence,
                "used_intent_default": not intent_recognized,
                "has_endpoint_fallback": selected.get("fallback") is not None,
            },
            "computed_result": {
                "endpoint": selected["url"],
                "model": selected["model"],
                "fallback": selected.get("fallback"),
            },
        }

    def _route_request(self, payload: ModelRouterRequest) -> dict[str, object]:
        """Generate complete routing decision."""
        selection = self._select_model(payload)
        metrics = selection.get("routing_metrics", {})

        return {
            "status": "success",
            "message": "Routing decision generated",
            "routing_metrics": metrics,
            "computed_result": {
                "routing_decision": {
                    "intent": metrics.get("detected_intent")
                    if isinstance(metrics, dict)
                    else None,
                    "endpoint": metrics.get("selected_endpoint")
                    if isinstance(metrics, dict)
                    else None,
                    "model": metrics.get("selected_model")
                    if isinstance(metrics, dict)
                    else None,
                    "confidence": metrics.get("confidence")
                    if isinstance(metrics, dict)
                    else None,
                },
                "request_params": {
                    "messages": [
                        {"role": m.role, "content": m.content} for m in payload.messages
                    ],
                    "temperature": payload.temperature,
                    "max_tokens": payload.max_tokens,
                    "top_p": payload.top_p,
                },
            },
        }


__all__ = ["HandlerModelRouter"]
