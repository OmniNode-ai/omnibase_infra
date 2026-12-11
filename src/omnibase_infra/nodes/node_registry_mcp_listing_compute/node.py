# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative compute node: is one registry row listed as an MCP tool source."""

from omnibase_core.nodes.node_compute import NodeCompute


class NodeRegistryMcpListingCompute(NodeCompute):
    """Apply the listing predicate to one row; the handler owns the logic."""
