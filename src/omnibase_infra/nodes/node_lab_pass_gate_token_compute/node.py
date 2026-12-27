# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""NodeLabPassGateTokenCompute: declarative compute node.

Names the one token a refused lab-pass gate read carries. All behavior is
declared in ``contract.yaml``.

Ticket: OMN-19233
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnibase_core.nodes.node_compute import NodeCompute

if TYPE_CHECKING:
    from omnibase_core.models.container.model_onex_container import ModelONEXContainer


class NodeLabPassGateTokenCompute(NodeCompute):
    """Compute node for the lab-pass gate refusal token.

    Capabilities: lab_pass.gate_token
    """

    def __init__(self, container: ModelONEXContainer) -> None:
        """Initialize the lab-pass gate token compute node."""
        super().__init__(container)


__all__: list[str] = ["NodeLabPassGateTokenCompute"]
