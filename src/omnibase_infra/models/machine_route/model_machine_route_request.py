# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to route a call to another machine of the caller's user."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict


class ModelMachineRouteRequest(BaseModel):
    """The caller's own attached session and the machine it wants to reach."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    caller_session_id: UUID
    target_edge_instance: str


__all__ = ["ModelMachineRouteRequest"]
