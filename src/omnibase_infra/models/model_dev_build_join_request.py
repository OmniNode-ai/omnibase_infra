# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The running and incoming merge sequence vectors of the dev lane (OMN-27318)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelMergeSequence(BaseModel):
    """The newest merge sequence of one repository."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo: str = Field(min_length=1)
    sequence: int = Field(ge=0)


class ModelDevBuildJoinRequest(BaseModel):
    """What the lane runs and the build a dispatch asks it to run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    running: tuple[ModelMergeSequence, ...]
    incoming: tuple[ModelMergeSequence, ...]
