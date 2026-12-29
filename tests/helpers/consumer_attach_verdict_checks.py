# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""How consumer attachment is graded, written down as checks (OMN-28647).

``ConsumerAttachVerdictChecks`` takes the grading under test as a parameter.
Today it is the old code (``tests/helpers/consumer_attach_verdict_old_code.py``);
the node that replaces it is put behind the same checks. Each ``check_*``
method names its source in its docstring: a requirement (ticket and criterion),
a recorded start, or the old code.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, model_validator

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
from omnibase_infra.runtime.models.model_contract_attach_gate_status import (
    ModelContractAttachGateStatus,
)


class EnumAttachReading(StrEnum):
    """Whether one source of the grading answered."""

    ANSWERED = "answered"
    NOT_AVAILABLE = "not_available"
    FAILED = "failed"


class EnumAttachGrade(StrEnum):
    """The grade of one part, or of the whole."""

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    CRITICAL = "CRITICAL"


class ModelExpectedGroup(BaseModel):
    """A group this runtime subscribed one topic with."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    topic: str
    group_id: str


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
    deadline_reading: EnumAttachReading = EnumAttachReading.ANSWERED
    deadline_status: ModelDispatchDeadlineStatus | None = None
    broker_reading: EnumAttachReading = EnumAttachReading.ANSWERED
    expected_groups: tuple[ModelExpectedGroup, ...] = ()
    broker_groups: tuple[ModelBrokerGroup, ...] = ()
    projections: tuple[ModelProjectionContractRef, ...] = ()
    idle_topics: tuple[str, ...] = ()
    awaiting_first_request: tuple[str, ...] = ()
    contracts: tuple[ModelAttachContractFacts, ...] = ()
    exclusions: tuple[ModelContractAttachExclusion, ...] = ()
    attempts: tuple[ModelAttachAttempt, ...] = ()

    @model_validator(mode="after")
    def _doubled_keys_are_refused(self) -> ModelAttachGradingRequest:
        _refuse_doubled(
            "sync group", ((g.topic, g.consumer_group) for g in self.sync_groups)
        )
        _refuse_doubled(
            "expected group", ((g.topic, g.group_id) for g in self.expected_groups)
        )
        _refuse_doubled("broker group", (g.group_id for g in self.broker_groups))
        _refuse_doubled("projection", (p.name for p in self.projections))
        _refuse_doubled("contract", (c.name for c in self.contracts))
        _refuse_doubled("exclusion", (e.contract_name for e in self.exclusions))
        for attempt in self.attempts:
            _refuse_doubled("attach result", (r.contract_name for r in attempt.results))
        return self


class ModelAttachGradingVerdict(BaseModel):
    """The grade of each part, the grade of the whole, and what is named."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    grade: EnumAttachGrade
    sync_grade: EnumAttachGrade
    sync_detail: str
    deadline_grade: EnumAttachGrade
    deadline_detail: str
    broker_grade: EnumAttachGrade
    broker_detail: str
    projection_grade: EnumAttachGrade
    projection_detail: str
    gate: ModelContractAttachGateStatus


AttachGrading = Callable[
    [ModelAttachGradingRequest], Awaitable[ModelAttachGradingVerdict]
]

WINDOW_SECONDS = 600.0
COMMAND_TOPIC = "onex.cmd.demo.do-work.v1"  # onex-topic-allow: check fixture
EVENT_TOPIC = "onex.evt.demo.work-done.v1"  # onex-topic-allow: check fixture


def sync_group(
    name: str,
    *,
    stalled_seconds: float = 0.0,
    last_rejoin_failed: bool = False,
) -> ModelConsumerSyncStatus:
    """One consumer group; not ready once its stall reaches ``WINDOW_SECONDS``."""
    return ModelConsumerSyncStatus(
        topic=EVENT_TOPIC,
        consumer_group=name,
        evaluated=True,
        reason=EnumConsumerStallReason.STALLED_BACKLOG_NOT_DRAINING
        if stalled_seconds > 0
        else EnumConsumerStallReason.NOT_STALLED_IDLE,
        backlog_records=16 if stalled_seconds > 0 else 0,
        seconds_since_last_record=stalled_seconds,
        stalled_seconds=stalled_seconds,
        assigned_partitions=1,
        broker_reachable=True,
        rejoin_count=1 if last_rejoin_failed else 0,
        last_rejoin_failed=last_rejoin_failed,
        unready_after_seconds=WINDOW_SECONDS,
    )


def deadline(
    orphaned: int, *, limit: int = 3, degrading: int | None = None
) -> ModelDispatchDeadlineStatus:
    """Abandoned dispatches; ``degrading`` are those still inside the grace."""
    return ModelDispatchDeadlineStatus(
        deadline_seconds=600.0,
        orphan_limit=limit,
        orphaned_dispatches=orphaned,
        degrading_orphans=orphaned if degrading is None else degrading,
        deadline_expiries_total=orphaned,
        oldest_orphan_age_seconds=612.0 if orphaned else 0.0,
        orphans=tuple(f"parked-record-{i}" for i in range(orphaned)),
    )


def covered(
    count: int, state: str
) -> tuple[tuple[ModelExpectedGroup, ...], tuple[ModelBrokerGroup, ...]]:
    """``count`` expected groups and the broker listing each in ``state``."""
    expected = tuple(
        ModelExpectedGroup(topic=f"topic-{i}", group_id=f"group-{i}")
        for i in range(count)
    )
    listed = tuple(ModelBrokerGroup(group_id=g.group_id, state=state) for g in expected)
    return expected, listed


def projection(name: str, topic: str) -> ModelProjectionContractRef:
    """A projection contract that must consume ``topic``."""
    return ModelProjectionContractRef(name=name, subscribe_topics=(topic,))


def facts(
    name: str,
    *,
    topics: tuple[str, ...] = (COMMAND_TOPIC,),
    plugin_managed: bool = False,
    has_handler_routing: bool = True,
) -> ModelAttachContractFacts:
    """A contract that by default takes a command."""
    return ModelAttachContractFacts(
        name=name,
        subscribe_topics=topics,
        plugin_managed=plugin_managed,
        has_handler_routing=has_handler_routing,
    )


def attempt(*outcomes: tuple[str, EnumContractAttachStatus]) -> ModelAttachAttempt:
    """One attach attempt from ``(contract name, status)`` pairs."""
    return ModelAttachAttempt(
        results=tuple(
            ModelContractAttachResult(contract_name=name, status=status)
            for name, status in outcomes
        )
    )


def exclusion(
    name: str, reason: EnumContractAttachExclusionReason
) -> ModelContractAttachExclusion:
    """A contract the boot says it will not attempt."""
    return ModelContractAttachExclusion(contract_name=name, reason=reason)


class ConsumerAttachVerdictChecks:
    """The behaviour any grading of consumer attachment has to show."""

    def __init__(self, grade: AttachGrading) -> None:
        self.grade = grade

    async def check_one_group_that_is_not_ready_is_critical(self) -> None:
        """OMN-28647 AC1, OMN-18640 AC1: one group that is not ready is CRITICAL."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(
                    sync_group("group-a"),
                    sync_group("group-bad", stalled_seconds=900.0),
                    sync_group("group-c"),
                )
            )
        )
        assert verdict.sync_grade is EnumAttachGrade.CRITICAL, verdict.sync_detail
        assert verdict.grade is EnumAttachGrade.CRITICAL, verdict.sync_detail
        assert "group-bad" in verdict.sync_detail, verdict.sync_detail

    async def check_a_stall_inside_its_window_is_named_but_no_fault(self) -> None:
        """OMN-28647 AC1, OMN-22291: a stall inside its window is named but no fault."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(sync_group("group-held", stalled_seconds=200.0),)
            )
        )
        assert verdict.sync_grade is EnumAttachGrade.HEALTHY, verdict.sync_detail
        assert verdict.grade is EnumAttachGrade.HEALTHY, verdict.sync_detail
        assert "group-held" in verdict.sync_detail, verdict.sync_detail

    async def check_the_window_is_an_exact_limit(self) -> None:
        """Old code ModelConsumerSyncStatus.ready: not ready from a stall equal to the window."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(sync_group("group-a", stalled_seconds=WINDOW_SECONDS - 1),)
            )
        )
        assert verdict.sync_grade is EnumAttachGrade.HEALTHY, verdict.sync_detail
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(sync_group("group-a", stalled_seconds=WINDOW_SECONDS),)
            )
        )
        assert verdict.sync_grade is EnumAttachGrade.CRITICAL, verdict.sync_detail

    async def check_a_failed_rejoin_is_a_fault_inside_the_window(self) -> None:
        """Old code ModelConsumerSyncStatus.ready: a failed rejoin is not ready."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(
                    sync_group(
                        "group-r", stalled_seconds=10.0, last_rejoin_failed=True
                    ),
                )
            )
        )
        assert verdict.sync_grade is EnumAttachGrade.CRITICAL, verdict.sync_detail
        assert "group-r" in verdict.sync_detail, verdict.sync_detail

    async def check_a_transport_that_cannot_answer_is_stated_and_not_failed(
        self,
    ) -> None:
        """OMN-28647 AC1, old code: a transport that cannot answer is stated, not failed."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_reading=EnumAttachReading.NOT_AVAILABLE,
                deadline_reading=EnumAttachReading.NOT_AVAILABLE,
                broker_reading=EnumAttachReading.NOT_AVAILABLE,
            )
        )
        assert verdict.grade is EnumAttachGrade.HEALTHY, verdict.sync_detail
        assert verdict.sync_grade is EnumAttachGrade.HEALTHY, verdict.sync_detail
        assert verdict.deadline_grade is EnumAttachGrade.HEALTHY, (
            verdict.deadline_detail
        )
        assert verdict.broker_grade is EnumAttachGrade.HEALTHY, verdict.broker_detail
        assert "not available" in verdict.sync_detail, verdict.sync_detail
        assert "not available" in verdict.deadline_detail, verdict.deadline_detail
        assert "skipped" in verdict.broker_detail, verdict.broker_detail

    async def check_a_failed_sync_read_is_degraded(self) -> None:
        """OMN-28647 AC1: a failed read is DEGRADED and never HEALTHY."""
        verdict = await self.grade(
            ModelAttachGradingRequest(sync_reading=EnumAttachReading.FAILED)
        )
        assert verdict.sync_grade is EnumAttachGrade.DEGRADED, verdict.sync_detail
        assert verdict.grade is EnumAttachGrade.DEGRADED, verdict.sync_detail

    async def check_a_failed_deadline_read_is_degraded(self) -> None:
        """OMN-28647 AC1, OMN-19355: a failed read is DEGRADED and never HEALTHY."""
        verdict = await self.grade(
            ModelAttachGradingRequest(deadline_reading=EnumAttachReading.FAILED)
        )
        assert verdict.deadline_grade is EnumAttachGrade.DEGRADED, (
            verdict.deadline_detail
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, verdict.deadline_detail

    async def check_a_failed_broker_read_is_degraded(self) -> None:
        """OMN-28647 AC1: a failed read is DEGRADED and never HEALTHY."""
        verdict = await self.grade(
            ModelAttachGradingRequest(broker_reading=EnumAttachReading.FAILED)
        )
        assert verdict.broker_grade is EnumAttachGrade.DEGRADED, verdict.broker_detail
        assert verdict.grade is EnumAttachGrade.DEGRADED, verdict.broker_detail

    async def check_the_worst_grade_wins(self) -> None:
        """OMN-28647 AC1: the worst grade wins."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(sync_group("group-bad", stalled_seconds=900.0),),
                deadline_reading=EnumAttachReading.FAILED,
            )
        )
        assert verdict.grade is EnumAttachGrade.CRITICAL, verdict.sync_detail
        verdict = await self.grade(
            ModelAttachGradingRequest(
                deadline_status=deadline(3),
                sync_reading=EnumAttachReading.FAILED,
            )
        )
        assert verdict.grade is EnumAttachGrade.CRITICAL, verdict.sync_detail
        verdict = await self.grade(
            ModelAttachGradingRequest(sync_reading=EnumAttachReading.FAILED)
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, verdict.sync_detail

    async def check_the_orphan_limit_is_an_exact_limit(self) -> None:
        """OMN-19355: CRITICAL at the orphan limit, DEGRADED under it."""
        verdict = await self.grade(
            ModelAttachGradingRequest(deadline_status=deadline(0))
        )
        assert verdict.deadline_grade is EnumAttachGrade.HEALTHY, (
            verdict.deadline_detail
        )
        verdict = await self.grade(
            ModelAttachGradingRequest(deadline_status=deadline(2))
        )
        assert verdict.deadline_grade is EnumAttachGrade.DEGRADED, (
            verdict.deadline_detail
        )
        verdict = await self.grade(
            ModelAttachGradingRequest(deadline_status=deadline(3))
        )
        assert verdict.deadline_grade is EnumAttachGrade.CRITICAL, (
            verdict.deadline_detail
        )

    async def check_orphans_past_the_grace_do_not_degrade(self) -> None:
        """OMN-20464: an orphan past its grace counts toward the limit but no longer degrades."""
        verdict = await self.grade(
            ModelAttachGradingRequest(deadline_status=deadline(2, degrading=0))
        )
        assert verdict.deadline_grade is EnumAttachGrade.HEALTHY, (
            verdict.deadline_detail
        )
        verdict = await self.grade(
            ModelAttachGradingRequest(deadline_status=deadline(3, degrading=0))
        )
        assert verdict.deadline_grade is EnumAttachGrade.CRITICAL, (
            verdict.deadline_detail
        )

    async def check_a_group_the_broker_holds_empty_is_not_healthy(self) -> None:
        """Old code consumer coverage: an expected group the broker lists Empty is DEGRADED and its topic named."""
        expected, listed = covered(1, "EMPTY")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=expected,
                broker_groups=listed,
            )
        )
        assert verdict.broker_grade is EnumAttachGrade.DEGRADED, verdict.broker_detail
        assert verdict.grade is EnumAttachGrade.DEGRADED, verdict.broker_detail
        assert "topic-0" in verdict.broker_detail, verdict.broker_detail
        expected, listed = covered(1, "STABLE")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=expected,
                broker_groups=listed,
            )
        )
        assert verdict.broker_grade is EnumAttachGrade.HEALTHY, verdict.broker_detail

    async def check_more_than_ten_uncovered_topics_is_critical(self) -> None:
        """Old code topic coverage: more than ten uncovered topics is CRITICAL."""
        expected, _ = covered(10, "STABLE")
        verdict = await self.grade(ModelAttachGradingRequest(expected_groups=expected))
        assert verdict.broker_grade is EnumAttachGrade.DEGRADED, verdict.broker_detail
        expected, _ = covered(11, "STABLE")
        verdict = await self.grade(ModelAttachGradingRequest(expected_groups=expected))
        assert verdict.broker_grade is EnumAttachGrade.CRITICAL, verdict.broker_detail

    async def check_a_contract_waiting_for_its_first_record_is_never_missing(
        self,
    ) -> None:
        """OMN-28647 AC1, OMN-21629, OMN-26316: a contract waiting for its first record is never missing."""
        expected, listed = covered(1, "STABLE")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=expected,
                broker_groups=listed,
                projections=(
                    projection("idle-one", "t-idle"),
                    projection("dormant-one", "t-dormant"),
                ),
                idle_topics=("t-idle",),
                awaiting_first_request=("dormant-one",),
                contracts=(facts("waiting"),),
                exclusions=(
                    exclusion(
                        "waiting",
                        EnumContractAttachExclusionReason.DEMAND_DEFERRED,
                    ),
                ),
            )
        )
        assert verdict.projection_grade is EnumAttachGrade.HEALTHY, (
            verdict.projection_detail
        )
        assert verdict.grade is EnumAttachGrade.HEALTHY, verdict.projection_detail
        assert "idle-one" not in verdict.projection_detail, verdict.projection_detail
        assert verdict.gate.ready is True, verdict.gate
        assert "waiting" not in verdict.gate.pending_contracts, verdict.gate

    async def check_a_projection_that_is_not_waiting_is_missing(self) -> None:
        """Old code projection attachment (OMN-16994): a declared projection with no consumer is missing and named."""
        expected, listed = covered(1, "STABLE")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=expected,
                broker_groups=listed,
                projections=(projection("lost-one", "t-lost"),),
            )
        )
        assert verdict.projection_grade is EnumAttachGrade.DEGRADED, (
            verdict.projection_detail
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, verdict.projection_detail
        assert "lost-one" in verdict.projection_detail, verdict.projection_detail

    async def check_only_contracts_that_take_commands_are_required(self) -> None:
        """OMN-17372: a contract is required when it subscribes a command topic, routes handlers and is not plugin managed."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=(
                    facts("takes-command"),
                    facts("events-only", topics=(EVENT_TOPIC,)),
                    facts("plugin", plugin_managed=True),
                    facts("unrouted", has_handler_routing=False),
                )
            )
        )
        assert verdict.gate.required_contracts == ("takes-command",)

    async def check_a_required_contract_with_no_result_blocks(self) -> None:
        """OMN-17372: a required contract blocks readiness until it is attached."""
        verdict = await self.grade(ModelAttachGradingRequest(contracts=(facts("a"),)))
        assert verdict.gate.ready is False
        assert verdict.gate.pending_contracts == ("a",)
        for status in (
            EnumContractAttachStatus.NOT_READY,
            EnumContractAttachStatus.FAILED,
        ):
            verdict = await self.grade(
                ModelAttachGradingRequest(
                    contracts=(facts("a"),),
                    attempts=(attempt(("a", status)),),
                )
            )
            assert verdict.gate.ready is False
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=(facts("a"),),
                attempts=(attempt(("a", EnumContractAttachStatus.ATTACHED)),),
            )
        )
        assert verdict.gate.ready is True

    async def check_the_newest_attach_attempt_wins(self) -> None:
        """OMN-15215: the newest result for a contract wins."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=(facts("a"),),
                attempts=(
                    attempt(("a", EnumContractAttachStatus.NOT_READY)),
                    attempt(("a", EnumContractAttachStatus.ATTACHED)),
                ),
            )
        )
        assert verdict.gate.ready is True
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=(facts("a"),),
                attempts=(
                    attempt(("a", EnumContractAttachStatus.ATTACHED)),
                    attempt(("a", EnumContractAttachStatus.NOT_READY)),
                ),
            )
        )
        assert verdict.gate.ready is False

    async def check_an_exclusion_never_hides_a_tried_contract(self) -> None:
        """OMN-17372: an exclusion never overrides a contract that was tried and did not attach."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=(facts("a"),),
                attempts=(attempt(("a", EnumContractAttachStatus.FAILED)),),
                exclusions=(
                    exclusion("a", EnumContractAttachExclusionReason.NOT_WIRED),
                ),
            )
        )
        assert verdict.gate.ready is False, verdict.gate
        assert verdict.gate.failed_contracts == ("a",), verdict.gate
