# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The lane and bounded sampling controls of the C28 bus lane access (OMN-28024)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelC28LaneRequest(BaseModel):
    """The lane to read and how often to sample it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    compose_project: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    samples: int = Field(default=4, ge=2)
    sample_interval: float = Field(default=30.0, ge=0, allow_inf_nan=False)
    injection_wait: float = Field(default=120.0, ge=0, allow_inf_nan=False)
