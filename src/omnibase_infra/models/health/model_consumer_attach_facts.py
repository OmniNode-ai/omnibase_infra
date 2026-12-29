# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelConsumerAttachFacts (OMN-28648)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.enums.enum_attach_reading import EnumAttachReading
from omnibase_infra.models.health.model_attach_read_failure import (
    ModelAttachReadFailure,
)
from omnibase_infra.models.health.model_broker_group import ModelBrokerGroup
from omnibase_infra.models.health.model_expected_group import ModelExpectedGroup
from omnibase_infra.models.health.model_malformed_entry import ModelMalformedEntry
from omnibase_infra.models.health.model_projection_contract_ref import (
    ModelProjectionContractRef,
)
from omnibase_infra.models.health.model_runtime_health_dimension import (
    ModelRuntimeHealthDimension,
)
from omnibase_infra.runtime.models.model_contract_attach_gate_status import (
    ModelContractAttachGateStatus,
)


class ModelConsumerAttachFacts(BaseModel):
    """The facts grade_consumer_attach reads."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    broker_reading: EnumAttachReading
    broker_groups: tuple[ModelBrokerGroup, ...]
    broker_failure: ModelAttachReadFailure | None
    broker_client_missing: bool
    live_reading: EnumAttachReading
    live_groups: tuple[ModelExpectedGroup, ...]
    live_failure: ModelAttachReadFailure | None
    expected_groups: tuple[ModelExpectedGroup, ...]
    projections: tuple[ModelProjectionContractRef, ...]
    idle_topics: tuple[str, ...]
    awaiting_first_request: tuple[str, ...]
    malformed: tuple[ModelMalformedEntry, ...]
    grade_attach_readiness: ModelContractAttachGateStatus
    grade_consumer_sync: ModelRuntimeHealthDimension
    grade_dispatch_deadline: ModelRuntimeHealthDimension
    dimensions_before_coverage: tuple[ModelRuntimeHealthDimension, ...]
    dimensions_after_attachment: tuple[ModelRuntimeHealthDimension, ...]
    dimensions_after_deadline: tuple[ModelRuntimeHealthDimension, ...]
