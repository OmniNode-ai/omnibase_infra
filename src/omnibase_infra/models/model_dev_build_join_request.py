# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The running and incoming merge sequence vectors of the dev lane (OMN-27318)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.model_merge_sequence import ModelMergeSequence


class ModelDevBuildJoinRequest(BaseModel):
    """What the lane runs and the build a dispatch asks it to run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    running: tuple[ModelMergeSequence, ...]
    incoming: tuple[ModelMergeSequence, ...]
