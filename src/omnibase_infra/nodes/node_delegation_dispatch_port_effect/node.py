# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declarative EFFECT node for the deployed delegation dispatch port.

All behavior is defined in contract.yaml and delegated to
RuntimeDelegationDispatchPort.

Ticket: OMN-18925
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnibase_core.nodes.node_effect import NodeEffect

if TYPE_CHECKING:
    from omnibase_core.models.container.model_onex_container import ModelONEXContainer


class NodeDelegationDispatchPortEffect(NodeEffect):
    """Declarative effect node for the deployed delegation dispatch port.

    Handler:
        - ``RuntimeDelegationDispatchPort`` (``omnibase_infra.handlers``):
          publish one delegation command and return the terminal's result.
    """

    def __init__(self, container: ModelONEXContainer) -> None:
        """Initialize the delegation dispatch port effect node."""
        super().__init__(container)


__all__: list[str] = ["NodeDelegationDispatchPortEffect"]
