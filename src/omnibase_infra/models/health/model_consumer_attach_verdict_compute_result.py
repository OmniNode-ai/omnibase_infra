# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelConsumerAttachVerdictComputeResult (OMN-28648)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.health.model_attach_grading_verdict import (
    ModelAttachGradingVerdict,
)


class ModelConsumerAttachVerdictComputeResult(BaseModel):
    """The declared output of the node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    grade_consumer_attach: ModelAttachGradingVerdict
