# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Whether a dev member command belongs to another host (OMN-27442)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelMemberCommandFenceDecision(BaseModel):
    """The host a member command names and whether this agent can never serve it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    foreign: bool
    #: The host the member key names; empty for an ordinary rebuild.
    host: str = ""
    reason: str = ""
