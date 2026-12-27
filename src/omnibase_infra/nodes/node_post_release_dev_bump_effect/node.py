# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative node; the file writes belong to the routed handler."""

from omnibase_core.nodes.node_effect import NodeEffect


class NodePostReleaseDevBumpEffect(NodeEffect):
    """Write the evidence of the version bump that follows a release."""
