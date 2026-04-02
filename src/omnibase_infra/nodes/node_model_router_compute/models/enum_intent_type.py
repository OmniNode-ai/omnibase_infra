# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Intent type enum for LLM request routing.

Ported from archive: omninode_bridge/nodes/model_router_compute/models/enum_intent_type.py
"""

from enum import Enum


class EnumIntentType(str, Enum):
    """Intent types for LLM request routing."""

    CODE_GENERATION = "code_generation"
    FUNCTION_CALLING = "function_calling"
    VISION = "vision"
    DEEP_REASONING = "deep_reasoning"
    DOCUMENTATION = "documentation"
    CHAT = "chat"
    EMBEDDINGS = "embeddings"
    UNKNOWN = "unknown"


__all__ = ["EnumIntentType"]
