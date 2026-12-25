# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The topics and kinds of the C28 bus lane access, as the C28 node's contract declares them (OMN-28024)."""

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.model_c28_lane_kind import ModelC28LaneKind


class ModelC28LaneSettings(BaseModel):
    """What the lane reads: the exposure, the applied topic, the seam's dead-letter topic and the kinds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exposure_topic: str = Field(min_length=1)
    applied_topic: str = Field(min_length=1)
    seam_dlq_topic: str = Field(min_length=1)
    kinds: tuple[ModelC28LaneKind, ...] = Field(min_length=1)
