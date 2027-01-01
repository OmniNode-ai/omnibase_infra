# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative compute node: apply one generation event to an announcer's state."""

from omnibase_core.nodes.node_compute import NodeCompute


class NodeRegistryGenerationCommitCompute(NodeCompute):
    """Apply one claim, announcement or roster commit; the handler owns the logic."""
