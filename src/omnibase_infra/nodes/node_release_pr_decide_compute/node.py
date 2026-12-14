# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative node; the release PR decision belongs to the routed handler."""

from omnibase_core.nodes.node_compute import NodeCompute


class NodeReleasePrDecideCompute(NodeCompute):
    """Decide the release PR action and the older release PRs it supersedes."""
