# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 OmniNode Team
"""NodeLabStableHostCheckCompute: declarative compute node.

Judges each lab host's running runtime digest and health reading against the
lab stable pin. All behavior is declared in ``contract.yaml``.

Ticket: OMN-27245
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnibase_core.nodes.node_compute import NodeCompute

if TYPE_CHECKING:
    from omnibase_core.models.container.model_onex_container import ModelONEXContainer


class NodeLabStableHostCheckCompute(NodeCompute):
    """Compute node for the lab stable host check.

    Capabilities: lab_stable.host_check
    """

    def __init__(self, container: ModelONEXContainer) -> None:
        """Initialize the lab stable host check compute node."""
        super().__init__(container)


__all__: list[str] = ["NodeLabStableHostCheckCompute"]
