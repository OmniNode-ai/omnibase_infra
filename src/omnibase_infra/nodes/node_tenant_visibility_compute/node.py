# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative node; visibility and copy-back logic belong to the routed handlers."""

from omnibase_core.nodes.node_compute import NodeCompute


class NodeTenantVisibilityCompute(NodeCompute):
    """Decide which runs a tenant reads and whether copy-back is allowed."""
