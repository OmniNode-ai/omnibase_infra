# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelAttachGradingVerdict (OMN-28648)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.enums.enum_attach_grade import EnumAttachGrade
from omnibase_infra.models.health.model_runtime_health_dimension import (
    ModelRuntimeHealthDimension,
)
from omnibase_infra.runtime.models.model_contract_attach_gate_status import (
    ModelContractAttachGateStatus,
)


class ModelAttachGradingVerdict(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    grade: EnumAttachGrade
    dimensions: tuple[ModelRuntimeHealthDimension, ...]
    gate: ModelContractAttachGateStatus
    consumer_group_count: int
    empty_consumer_group_count: int
    uncovered_topic_count: int
    unattached_projections: tuple[str, ...]
    dormant_projections: tuple[str, ...]
