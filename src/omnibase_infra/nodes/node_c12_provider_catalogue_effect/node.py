# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative C12 provider-catalogue check effect node (OMN-26963)."""

from omnibase_core.nodes.node_effect import NodeEffect


class NodeC12ProviderCatalogueEffect(NodeEffect):
    """All check behaviour is owned by the contract-routed handler."""
