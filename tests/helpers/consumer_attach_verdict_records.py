# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The records the grading of consumer attachment reads and answers (OMN-28647)."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from omnibase_infra.event_bus.enum_contract_attach_exclusion_reason import (
    EnumContractAttachExclusionReason,
)
from omnibase_infra.event_bus.enum_contract_attach_status import (
    EnumContractAttachStatus,
)
from omnibase_infra.event_bus.model_contract_attach_exclusion import (
    ModelContractAttachExclusion,
)
from omnibase_infra.event_bus.model_contract_attach_result import (
    ModelContractAttachResult,
)
from omnibase_infra.models.health.enum_consumer_stall_reason import (
    EnumConsumerStallReason,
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
    """Whether one source of the grading answered."""

    ANSWERED = "answered"
    NOT_AVAILABLE = "not_available"
    FAILED = "failed"


class EnumReadingSource(StrEnum):
    """The source of a reading."""

    SYNC = "sync"
    DEADLINE = "deadline"
    LIVE = "live"


class EnumAttachGrade(StrEnum):
    """The grade of one part, or of the whole."""

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    CRITICAL = "CRITICAL"


class ModelAttachReadFailure(BaseModel):
    """A failure to read one source."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    error_type: str
    error_text: str


class ModelMalformedEntry(BaseModel):
    """One malformed entry in a reading."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: EnumReadingSource
    index: int = Field(ge=0)
    identity: str | None
    detail: str


class ModelExpectedGroup(BaseModel):
    """A group this runtime subscribed one topic with."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_name: str
    topic: str
    base_group_id: str
    effective_group_id: str


class ModelBrokerGroup(BaseModel):
    """A group as the broker lists it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    group_id: str
    state: str


class ModelAttachContractFacts(BaseModel):
    """What the readiness rule reads from one contract."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    subscribe_topics: tuple[str, ...]
    plugin_managed: bool = False
    has_handler_routing: bool = True


class ModelAttachAttempt(BaseModel):
    """The results one attach attempt reported."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    results: tuple[ModelContractAttachResult, ...]


def _refuse_doubled(kind: str, keys: Iterable[object]) -> None:
    seen: set[object] = set()
    for key in keys:
        if key in seen:
            raise ValueError(f"doubled {kind}: {key}")
        seen.add(key)


class ModelAttachGradingRequest(BaseModel):
    """Everything the grading reads, as one record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sync_reading: EnumAttachReading = EnumAttachReading.ANSWERED
    sync_groups: tuple[ModelConsumerSyncStatus, ...] = ()
    sync_failure: ModelAttachReadFailure | None = None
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
    contracts: tuple[ModelAttachContractFacts, ...] = ()
    exclusions: tuple[ModelContractAttachExclusion, ...] = ()
    attempts: tuple[ModelAttachAttempt, ...] = ()
    malformed: tuple[ModelMalformedEntry, ...] = ()

    @model_validator(mode="after")
    def _validate(self) -> ModelAttachGradingRequest:
        _refuse_doubled(
            "sync group", ((g.topic, g.consumer_group) for g in self.sync_groups)
        )
        _refuse_doubled(
            "expected group",
            ((g.topic, g.base_group_id) for g in self.expected_groups),
        )
        _refuse_doubled(
            "live group",
            ((g.topic, g.base_group_id) for g in self.live_groups),
        )
        _refuse_doubled("broker group", (g.group_id for g in self.broker_groups))
        _refuse_doubled("projection", (p.name for p in self.projections))
        _refuse_doubled("contract", (c.name for c in self.contracts))
        _refuse_doubled("exclusion", (e.contract_name for e in self.exclusions))
        for attempt in self.attempts:
            _refuse_doubled("attach result", (r.contract_name for r in attempt.results))
        _refuse_doubled(
            "malformed entry",
            ((m.source, m.index) for m in self.malformed),
        )

        for source, reading, failure in (
            ("sync", self.sync_reading, self.sync_failure),
            ("deadline", self.deadline_reading, self.deadline_failure),
            ("broker", self.broker_reading, self.broker_failure),
            ("live", self.live_reading, self.live_failure),
        ):
            if reading == EnumAttachReading.FAILED and failure is None:
                raise ValueError(
                    f"{source} reading is FAILED but {source}_failure is None"
                )
            if reading != EnumAttachReading.FAILED and failure is not None:
                raise ValueError(
                    f"{source} reading is not FAILED but {source}_failure is set"
                )

        if self.sync_reading != EnumAttachReading.ANSWERED and self.sync_groups:
            raise ValueError("sync source carries data but reading is not ANSWERED")
        if (
            self.deadline_reading != EnumAttachReading.ANSWERED
            and self.deadline_status is not None
        ):
            raise ValueError("deadline source carries data but reading is not ANSWERED")
        if self.broker_reading != EnumAttachReading.ANSWERED and self.broker_groups:
            raise ValueError("broker source carries data but reading is not ANSWERED")
        if self.live_reading != EnumAttachReading.ANSWERED and self.live_groups:
            raise ValueError("live source carries data but reading is not ANSWERED")

        if (
            self.broker_client_missing
            and self.broker_reading != EnumAttachReading.NOT_AVAILABLE
        ):
            raise ValueError(
                "broker_client_missing is True but broker_reading is not NOT_AVAILABLE"
            )

        for entry in self.malformed:
            source_reading = {
                EnumReadingSource.SYNC: self.sync_reading,
                EnumReadingSource.DEADLINE: self.deadline_reading,
                EnumReadingSource.LIVE: self.live_reading,
            }[entry.source]
            if source_reading != EnumAttachReading.ANSWERED:
                raise ValueError(
                    f"malformed entry has source {entry.source} whose reading is not ANSWERED"
                )

        if (
            self.deadline_reading == EnumAttachReading.ANSWERED
            and self.deadline_status is None
            and not any(m.source == EnumReadingSource.DEADLINE for m in self.malformed)
        ):
            raise ValueError(
                "answered deadline reading has no deadline status "
                "and no malformed entry for it"
            )

        for group in self.expected_groups:
            if group.effective_group_id == group.base_group_id:
                raise ValueError(
                    f"base id in the place of the effective id: {group.effective_group_id}"
                )
        seen_effective: set[str] = set()
        for group in self.expected_groups:
            if group.effective_group_id in seen_effective:
                raise ValueError(
                    f"one effective id used by two expected groups: {group.effective_group_id}"
                )
            seen_effective.add(group.effective_group_id)

        return self


class ModelAttachGradingVerdict(BaseModel):
    """The grade of each part, the grade of the whole, and what is named."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    grade: EnumAttachGrade
    dimensions: tuple[ModelRuntimeHealthDimension, ...]
    gate: ModelContractAttachGateStatus

    @model_validator(mode="after")
    def _doubled_dimensions_are_refused(self) -> ModelAttachGradingVerdict:
        _refuse_doubled("dimension", (d.name for d in self.dimensions))
        return self

    def dimension(self, name: str) -> ModelRuntimeHealthDimension | None:
        """Return the dimension with the given name, or None."""
        for d in self.dimensions:
            if d.name == name:
                return d
        return None
