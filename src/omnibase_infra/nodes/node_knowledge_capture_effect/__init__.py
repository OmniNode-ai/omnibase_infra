# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Node Knowledge Capture Effect — knowledge artifact persistence.

Consolidates three archive knowledge pipeline sub-agents into a single
ONEX EFFECT node:
- Debug log capture with causality analysis and quality scoring
- PR/ticket intelligence with pattern linking
- Velocity metrics with productivity pattern analysis

Archive source: omnibase_5/src/omnibase/sub_agents/knowledge_pipeline
"""

from omnibase_infra.nodes.node_knowledge_capture_effect.handlers import (
    HandlerKnowledgeCapture,
)
from omnibase_infra.nodes.node_knowledge_capture_effect.node import (
    NodeKnowledgeCaptureEffect,
)
from omnibase_infra.nodes.node_knowledge_capture_effect.registry import (
    RegistryInfraKnowledgeCaptureEffect,
)

__all__: list[str] = [
    "HandlerKnowledgeCapture",
    "NodeKnowledgeCaptureEffect",
    "RegistryInfraKnowledgeCaptureEffect",
]
