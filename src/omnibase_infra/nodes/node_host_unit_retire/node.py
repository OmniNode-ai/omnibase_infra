# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative node for retiring a declared host unit."""

from omnibase_core.nodes.node_effect import NodeEffect


class NodeHostUnitRetire(NodeEffect):
    """Disable, stop and remove a declared host unit, then drop it from the host manifest."""
