# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Model router compute - declarative compute node for LLM routing.

Pure COMPUTE node for intelligent LLM request routing. Detects intent
from messages and selects the appropriate model endpoint. All logic
is delegated to HandlerModelRouter.

Archive source: omninode_bridge/src/omninode_bridge/nodes/model_router_compute
"""

from __future__ import annotations

from omnibase_core.nodes.node_compute import NodeCompute


class NodeModelRouterCompute(NodeCompute):
    """Declarative compute node for LLM request routing.

    All behavior is defined in contract.yaml - no custom logic here.
    """

    # Pure declarative shell - all behavior defined in contract.yaml


__all__ = ["NodeModelRouterCompute"]
