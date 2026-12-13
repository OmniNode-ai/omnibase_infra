# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 OmniNode Team
"""NodeEphemeralRuntimePlanCompute — declarative compute node.

Renders the plan for one ephemeral runtime per proof
(``ephemeral_runtime.plan``) and reads the run effect's report into a receipt
naming the candidate digest (``ephemeral_runtime.receipt``). Both are pure; the
host work between them is ``node_lab_proof_run_effect``.

All behavior is declared in ``contract.yaml``. No custom logic here.

Ticket: OMN-27241
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnibase_core.nodes.node_compute import NodeCompute

if TYPE_CHECKING:
    from omnibase_core.models.container.model_onex_container import ModelONEXContainer


class NodeEphemeralRuntimePlanCompute(NodeCompute):
    """Compute node for ephemeral runtime plans and receipts.

    Capabilities: ephemeral_runtime.plan, ephemeral_runtime.receipt
    """

    def __init__(self, container: ModelONEXContainer) -> None:
        """Initialize the ephemeral runtime plan compute node."""
        super().__init__(container)


__all__: list[str] = ["NodeEphemeralRuntimePlanCompute"]
