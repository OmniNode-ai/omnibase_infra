# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev lane's decision on an incoming build vector (OMN-27318)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.enums.enum_dev_build_join_verdict import EnumDevBuildJoinVerdict
from omnibase_infra.models.model_dev_build_join_request import ModelMergeSequence


class ModelDevBuildJoinDecision(BaseModel):
    """The verdict and the vector the lane runs after it, sorted by repository."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: EnumDevBuildJoinVerdict
    target: tuple[ModelMergeSequence, ...]
