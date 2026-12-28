# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative compute node for the consumer attach verdict (OMN-28648)."""

from omnibase_core.nodes.node_compute import NodeCompute


class NodeConsumerAttachVerdictCompute(NodeCompute):
    """Grade consumer attachment through the contract's pure handler."""
