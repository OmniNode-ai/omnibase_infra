# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Node lab shadow roll -- the lab Kubernetes lane follows each dev roll (OMN-27565).

Declarative effect node bound to ``contract.yaml``. All behaviour is in
``HandlerLabShadowRoll``; the deploy agent loads that handler from its own
checkout (its venv carries a released omnibase_infra that predates it).
"""

from omnibase_infra.nodes.node_lab_shadow_roll_effect.node import (
    NodeLabShadowRollEffect,
)

__all__ = ["NodeLabShadowRollEffect"]
