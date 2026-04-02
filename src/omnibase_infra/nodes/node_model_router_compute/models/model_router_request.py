# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request model for model router compute node.

Ported from archive: omninode_bridge/nodes/model_router_compute/models/model_request.py
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.nodes.node_model_router_compute.models.model_chat_message import (
    ModelChatMessage,
)


class ModelRouterRequest(BaseModel):
    """Input for model router compute operations.

    Contains chat messages, optional tool definitions, and routing hints
    for intent detection and model selection.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation: str = Field(
        ...,
        description=(
            "Operation: router.detect_intent, router.select_model, "
            "or router.route_request"
        ),
    )

    messages: tuple[ModelChatMessage, ...] = Field(
        default_factory=tuple,
        description="Chat messages to analyze for intent detection",
    )

    model: str = Field(
        default="auto",
        description="Model identifier ('auto' for auto-detection)",
    )
    temperature: float = Field(
        default=0.7, description="Sampling temperature", ge=0.0, le=2.0
    )
    max_tokens: int | None = Field(
        default=None, description="Maximum tokens to generate"
    )
    top_p: float = Field(default=0.95, description="Nucleus sampling parameter")

    tools: tuple[dict[str, Any], ...] | None = Field(  # NOTE: OMN-7032 - tool schema
        default=None,
        description="Function/tool definitions for function calling detection",
    )

    # NOTE: OMN-7032 - routing hints from callers
    metadata: dict[str, Any] = Field(  # ONEX_EXCLUDE: dict_str_any
        default_factory=dict,
        description="Routing metadata (intent hints, priority, etc.)",
    )


__all__ = ["ModelRouterRequest"]
