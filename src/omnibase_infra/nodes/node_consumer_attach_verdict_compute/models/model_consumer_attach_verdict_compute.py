# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Models of node_consumer_attach_verdict_compute."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, model_validator

from omnibase_infra.event_bus.model_contract_attach_exclusion import (
    ModelContractAttachExclusion,
)
from omnibase_infra.event_bus.model_contract_attach_result import (
    ModelContractAttachResult,
)
from omnibase_infra.models.health.model_consumer_sync_status import (
    ModelConsumerSyncStatus,
)
from omnibase_infra.models.health.model_dispatch_deadline_status import (
    ModelDispatchDeadlineStatus,
)
from omnibase_infra.models.health.model_projection_contract_ref import (
    ModelProjectionContractRef,
)
from omnibase_infra.models.health.model_runtime_health_dimension import (
    ModelRuntimeHealthDimension,
)
from omnibase_infra.runtime.models.model_contract_attach_gate_status import (
    ModelContractAttachGateStatus,
)


class EnumAttachReading(StrEnum):
    """One closed set of the protocol."""

    ANSWERED = "answered"
    NOT_AVAILABLE = "not_available"
    FAILED = "failed"


class EnumReadingSource(StrEnum):
    """One closed set of the protocol."""

    SYNC = "sync"
    DEADLINE = "deadline"
    LIVE = "live"


class EnumAttachGrade(StrEnum):
    """One closed set of the protocol."""

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    CRITICAL = "CRITICAL"


class ModelAttachReadFailure(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    error_type: str
    error_text: str


class ModelMalformedEntry(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: EnumReadingSource
    index: int
    identity: str | None
    detail: str


class ModelExpectedGroup(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_name: str
    topic: str
    base_group_id: str
    effective_group_id: str


class ModelBrokerGroup(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    group_id: str
    state: str


class ModelAttachContractFacts(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    subscribe_topics: tuple[str, ...]
    plugin_managed: bool = False
    has_handler_routing: bool = True


class ModelAttachAttempt(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    results: tuple[ModelContractAttachResult, ...]


class ModelAttachGradingVerdict(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    grade: EnumAttachGrade
    dimensions: tuple[ModelRuntimeHealthDimension, ...]
    gate: ModelContractAttachGateStatus


class ModelConsumerAttachVerdictComputeRequest(BaseModel):
    """The declared input of the node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contracts: tuple[ModelAttachContractFacts, ...] = ()
    exclusions: tuple[ModelContractAttachExclusion, ...] = ()
    attempts: tuple[ModelAttachAttempt, ...] = ()
    sync_reading: EnumAttachReading = EnumAttachReading.ANSWERED
    sync_groups: tuple[ModelConsumerSyncStatus, ...] = ()
    sync_failure: ModelAttachReadFailure | None = None
    malformed: tuple[ModelMalformedEntry, ...] = ()
    deadline_reading: EnumAttachReading = EnumAttachReading.NOT_AVAILABLE
    deadline_status: ModelDispatchDeadlineStatus | None = None
    deadline_failure: ModelAttachReadFailure | None = None
    broker_reading: EnumAttachReading = EnumAttachReading.ANSWERED
    broker_groups: tuple[ModelBrokerGroup, ...] = ()
    broker_failure: ModelAttachReadFailure | None = None
    broker_client_missing: bool = False
    live_reading: EnumAttachReading = EnumAttachReading.ANSWERED
    live_groups: tuple[ModelExpectedGroup, ...] = ()
    live_failure: ModelAttachReadFailure | None = None
    expected_groups: tuple[ModelExpectedGroup, ...] = ()
    projections: tuple[ModelProjectionContractRef, ...] = ()
    idle_topics: tuple[str, ...] = ()
    awaiting_first_request: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _readings_match_their_data(self) -> ModelConsumerAttachVerdictComputeRequest:
        """Refuse a reading whose failure or data does not fit it."""
        named = {entry.source for entry in self.malformed}
        sources = (
            (
                "sync",
                self.sync_reading,
                self.sync_failure,
                bool(self.sync_groups) or EnumReadingSource.SYNC in named,
            ),
            (
                "deadline",
                self.deadline_reading,
                self.deadline_failure,
                self.deadline_status is not None or EnumReadingSource.DEADLINE in named,
            ),
            (
                "broker",
                self.broker_reading,
                self.broker_failure,
                bool(self.broker_groups),
            ),
            (
                "live",
                self.live_reading,
                self.live_failure,
                bool(self.live_groups) or EnumReadingSource.LIVE in named,
            ),
        )
        for name, reading, failure, holds_data in sources:
            if (failure is not None) != (reading is EnumAttachReading.FAILED):
                raise ValueError(
                    f"{name}: a failure is given exactly for a failed reading"
                )
            if holds_data and reading is not EnumAttachReading.ANSWERED:
                raise ValueError(f"{name}: data is given only for an answered reading")
        if (
            self.deadline_reading is EnumAttachReading.ANSWERED
            and self.deadline_status is None
            and EnumReadingSource.DEADLINE not in named
        ):
            raise ValueError(
                "deadline: answered without a record needs a malformed entry"
            )
        return self


class ModelConsumerAttachVerdictComputeResult(BaseModel):
    """The declared output of the node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    grade_consumer_attach: ModelAttachGradingVerdict
