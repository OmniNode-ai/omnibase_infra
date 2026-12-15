# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Node lab shadow roll (OMN-27565).

Zero custom logic: the behaviour is the handler named in ``contract.yaml``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnibase_core.nodes.node_effect import NodeEffect

if TYPE_CHECKING:
    from omnibase_core.models.container.model_onex_container import ModelONEXContainer


class NodeLabShadowRollEffect(NodeEffect):
    """Rolls the merged dev build into the shared lab Kubernetes namespace.

    Capability: lab_shadow_roll.roll
    """

    def __init__(self, container: ModelONEXContainer) -> None:
        super().__init__(container)


__all__: list[str] = ["NodeLabShadowRollEffect"]
