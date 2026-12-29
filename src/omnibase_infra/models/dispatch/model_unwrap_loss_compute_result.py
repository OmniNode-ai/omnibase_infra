# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelUnwrapLossComputeResult (OMN-28674)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.dispatch.model_unwrap_loss_level import ModelUnwrapLossLevel


class ModelUnwrapLossComputeResult(BaseModel):
    """The declared output of the node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    judge_level: ModelUnwrapLossLevel


__all__ = ["ModelUnwrapLossComputeResult"]
