# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Node Model Router Compute — intelligent LLM request routing.

Pure COMPUTE node that detects intent from chat messages and selects
the appropriate LLM model endpoint. Supports code generation, function
calling, vision, deep reasoning, documentation, chat, and embeddings.

Archive source: omninode_bridge/src/omninode_bridge/nodes/model_router_compute
"""

from omnibase_infra.nodes.node_model_router_compute.handlers import (
    HandlerModelRouter,
)
from omnibase_infra.nodes.node_model_router_compute.node import (
    NodeModelRouterCompute,
)
from omnibase_infra.nodes.node_model_router_compute.registry import (
    RegistryInfraModelRouterCompute,
)

__all__: list[str] = [
    "HandlerModelRouter",
    "NodeModelRouterCompute",
    "RegistryInfraModelRouterCompute",
]
