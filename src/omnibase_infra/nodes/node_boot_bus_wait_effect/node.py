# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative boot effect; the handler owns the wait."""

from omnibase_core.nodes.node_effect import NodeEffect


class NodeBootBusWaitEffect(NodeEffect):
    """Wait with backoff for the bus after a boot that died on it."""
