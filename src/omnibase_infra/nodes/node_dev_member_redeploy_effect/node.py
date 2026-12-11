# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative effect node; the handler owns the member rebuild and recreate."""

from omnibase_core.nodes.node_effect import NodeEffect


class NodeDevMemberRedeployEffect(NodeEffect):
    """Redeploy one dev runtime member from the current dev build."""
