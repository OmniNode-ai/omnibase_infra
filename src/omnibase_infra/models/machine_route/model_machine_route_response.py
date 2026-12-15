# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Answer to a machine route request."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict

from omnibase_infra.enums.enum_machine_route_outcome import (
    EnumMachineRouteOutcome,
)


class ModelMachineRouteResponse(BaseModel):
    """``target_session_id`` is set only when ``outcome`` is ``ROUTED``."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    outcome: EnumMachineRouteOutcome
    target_session_id: UUID | None = None
    # One reason per refusal kind; the same text for an offline, unknown and
    # other-user target so a refusal never confirms another user's machine.
    reason: str = ""


__all__ = ["ModelMachineRouteResponse"]
