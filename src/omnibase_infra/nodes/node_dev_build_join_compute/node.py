# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative compute node; the handler owns the join decision."""

from omnibase_core.nodes.node_compute import NodeCompute


class NodeDevBuildJoinCompute(NodeCompute):
    """Decide how an incoming build's merge sequence vector meets the dev lane's."""
