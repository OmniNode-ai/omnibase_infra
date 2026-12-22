# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""NodePreprTeardownSlot: declarative compute node.

Decides when a pre-PR slot whose release does not finish becomes one alarm.
All behavior is declared in ``contract.yaml``.

Ticket: OMN-18896
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnibase_core.nodes.node_compute import NodeCompute

if TYPE_CHECKING:
    from omnibase_core.models.container.model_onex_container import ModelONEXContainer


class NodePreprTeardownSlot(NodeCompute):
    """Compute node for a pre-PR slot's unfinished release.

    Capabilities: prepr_slot.stuck_release
    """

    def __init__(self, container: ModelONEXContainer) -> None:
        """Initialize the slot teardown compute node."""
        super().__init__(container)


__all__: list[str] = ["NodePreprTeardownSlot"]
