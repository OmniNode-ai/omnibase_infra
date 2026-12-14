# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative compute node; the handler owns the verdict."""

from omnibase_core.nodes.node_compute import NodeCompute


class NodeMemberCommandFenceCompute(NodeCompute):
    """Decide whether a dev member command names a host other than the agent's own."""
