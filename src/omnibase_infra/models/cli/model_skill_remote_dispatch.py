# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The remote dispatch locus one ``onex skill`` mapping declares (OMN-21110)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelSkillRemoteDispatch(BaseModel):
    """Publish this skill's command to a deployed lane and host no node.

    The parsed CLI arguments are nested under ``request_field`` and the caller's
    tenant under ``access_field``, which together are the node contract's input
    model. The same tenant is stamped on the command envelope.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    lane: str = Field(min_length=1, description="Declared lane id to publish to.")
    request_field: str = Field(default="request", min_length=1)
    access_field: str = Field(default="access", min_length=1)


__all__ = ["ModelSkillRemoteDispatch"]
