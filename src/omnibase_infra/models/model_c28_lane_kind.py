# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One consumer-group kind the C28 bus lane access grades (OMN-28024)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelC28LaneKind(BaseModel):
    """A kind, the prefix of its consumer group after the environment segment, its topic and its counter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(min_length=1)
    group_prefix: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    counter: str = Field(min_length=1)
