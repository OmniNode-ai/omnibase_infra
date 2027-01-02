# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative compute node for the event bus recovery watch."""

from omnibase_core.nodes.node_compute import NodeCompute


class NodeEventBusRecoveryWatchCompute(NodeCompute):
    """Decide what a lost broker needs through the contract's pure handler."""
