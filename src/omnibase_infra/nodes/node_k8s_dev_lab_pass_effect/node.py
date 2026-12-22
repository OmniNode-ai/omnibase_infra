# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative lab Kubernetes dev lane lab-pass effect node (OMN-18145)."""

from omnibase_core.nodes.node_effect import NodeEffect


class NodeK8sDevLabPassEffect(NodeEffect):
    """All behaviour is owned by the contract-routed handler."""
