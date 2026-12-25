# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The lane whose stored shutdown drain bound a recreate asks for (OMN-27109)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelRecreateStopDrainRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    lane: str = Field(..., min_length=1)
