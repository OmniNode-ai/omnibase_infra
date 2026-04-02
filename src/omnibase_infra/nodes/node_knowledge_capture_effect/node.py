# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Knowledge capture effect - declarative effect node for knowledge persistence.

Consolidates archive knowledge pipeline sub-agents (debug log capture,
PR/ticket capture, velocity capture) into a single ONEX EFFECT node.
All business logic is delegated to HandlerKnowledgeCapture.

Archive source: omnibase_5/src/omnibase/sub_agents/knowledge_pipeline
"""

from __future__ import annotations

from omnibase_core.nodes.node_effect import NodeEffect


class NodeKnowledgeCaptureEffect(NodeEffect):
    """Declarative effect node for knowledge artifact capture.

    All behavior is defined in contract.yaml - no custom logic here.
    """

    # Pure declarative shell - all behavior defined in contract.yaml


__all__ = ["NodeKnowledgeCaptureEffect"]
