# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelGatewayAttachment -- everything one successful attach hands the client.

``session``, ``renewal`` and ``session_event`` are the node's own models, so the
two sides cannot drift. ``renewal`` is REQUIRED here, matching the node and not
the edge: an unattended client with no renewal policy is the OMN-15952 gap.
``session_event`` is the node's bus payload, which the attach answer also
carries; it is declared so ``extra="forbid"`` still refuses every other key, and
optional because a client that builds this from what it acts on omits it
(OMN-28109).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.gateway.model_gateway_session_event import (
    ModelGatewaySessionEvent,
)
from omnibase_infra.nodes.node_gateway_attach_effect.models.model_gateway_renewal_directive import (
    ModelGatewayRenewalDirective,
)
from omnibase_infra.nodes.node_gateway_attach_effect.models.model_gateway_session import (
    ModelGatewaySession,
)

__all__ = ["ModelGatewayAttachment"]


class ModelGatewayAttachment(BaseModel):
    """A live gateway session plus the terms for keeping it."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    session: ModelGatewaySession
    heartbeat_interval_seconds: int = Field(gt=0)
    renewal: ModelGatewayRenewalDirective
    session_event: ModelGatewaySessionEvent | None = None
