# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A dev member command and the host the agent runs on (OMN-27442)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelMemberCommandFenceRequest(BaseModel):
    """What the caller read: the command's member key and this machine's host label."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: A host key or ``delegation:<host>``; empty is the ordinary rebuild.
    member: str
    #: This machine's first hostname label, lower case.
    agent_host: str
