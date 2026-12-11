# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One request to recover a lane's broker, read from the agent's local trigger file (OMN-27398)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelDevBrokerRecoverRequest(BaseModel):
    """The lane the trigger names and who wrote it.

    ``runtime_lane`` is a string, not the agent's enum: the handler is loaded from the
    checkout into the agent's process and imports nothing of the agent. Only ``dev`` is
    recovered; the handler refuses any other value with a typed error.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    runtime_lane: str = Field(min_length=1)
    requested_by: str = Field(min_length=1)
