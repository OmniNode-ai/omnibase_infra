# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""How consumer attachment is graded, written down as checks (OMN-28647).

``ConsumerAttachVerdictChecks`` takes the grading under test as a parameter.
Today it is the old code (``tests/helpers/consumer_attach_verdict_old_code.py``);
the node that replaces it is put behind the same checks. Each ``check_*``
method names its source in its docstring: a requirement (ticket and criterion),
a recorded start, or the old code. ``ConsumerAttachVerdictDifferenceChecks``
holds the places where the old code does what the ticket's words forbid; a
replacement passes those and not the old behaviour.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from omnibase_infra.enums import EnumConsumerGroupPurpose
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
from omnibase_infra.models import ModelNodeIdentity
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
from omnibase_infra.utils import (
    apply_instance_discriminator,
    compute_consumer_group_id,
)
from tests.helpers.consumer_attach_verdict_records import (
    EnumAttachGrade,
    EnumAttachReading,
    EnumReadingSource,
    ModelAttachAttempt,
    ModelAttachContractFacts,
    ModelAttachGradingRequest,
    ModelAttachGradingVerdict,
    ModelAttachReadFailure,
    ModelBrokerGroup,
    ModelExpectedGroup,
    ModelMalformedEntry,
)

AttachGrading = Callable[
    [ModelAttachGradingRequest], Awaitable[ModelAttachGradingVerdict]
]

WINDOW_SECONDS = 600.0
COMMAND_TOPIC = "onex.cmd.demo.do-work.v1"  # onex-topic-allow: check fixture
EVENT_TOPIC = "onex.evt.demo.work-done.v1"  # onex-topic-allow: check fixture
#: The environment, service, version and instance the group ids are built from.
GROUP_ENV = "local"
GROUP_SERVICE = "omnibase_infra"
GROUP_VERSION = "1.0.0"
GROUP_INSTANCE = "inst-1"
BROKER_DIMENSIONS = ("consumer_coverage", "empty_consumer_groups", "topic_coverage")
GATE_TUPLES = (
    "required_contracts",
    "attached_contracts",
    "not_ready_contracts",
    "failed_contracts",
    "pending_contracts",
)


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


def expected_group(contract_name: str, topic: str) -> ModelExpectedGroup:
    """The group the runtime subscribes ``topic`` with for ``contract_name``.

    The ids are built by the shared identity functions, so the base id and the
    effective Kafka id differ the way they differ on a runtime.
    """
    base = compute_consumer_group_id(
        ModelNodeIdentity(
            env=GROUP_ENV,
            service=GROUP_SERVICE,
            node_name=contract_name,
            version=GROUP_VERSION,
        ),
        EnumConsumerGroupPurpose.CONSUME,
    )
    discriminated = apply_instance_discriminator(base, GROUP_INSTANCE)
    return ModelExpectedGroup(
        contract_name=contract_name,
        topic=topic,
        base_group_id=base,
        effective_group_id=f"{discriminated}.__t.{topic}",
    )


def listing(group_id: str, state: str = "STABLE") -> ModelBrokerGroup:
    """One group as the broker lists it."""
    return ModelBrokerGroup(group_id=group_id, state=state)


def covered(
    count: int, state: str
) -> tuple[tuple[ModelExpectedGroup, ...], tuple[ModelBrokerGroup, ...]]:
    """``count`` expected groups and the broker listing each in ``state``."""
    expected = tuple(
        expected_group(f"c{i:02d}", f"topic-{i:02d}") for i in range(count)
    )
    listed = tuple(listing(g.effective_group_id, state) for g in expected)
    return expected, listed


def uncovered(groups: tuple[ModelExpectedGroup, ...]) -> str:
    """The topic-coverage detail that names ``groups`` as expected by contract."""
    named = ", ".join(
        f"{g.topic} ({g.contract_name}: {g.effective_group_id})" for g in groups[:5]
    )
    if len(groups) > 5:
        named += f" … +{len(groups) - 5} more"
    return f"{len(groups)} subscribe topic(s) have no active consumer group: {named}"


def failure(error_type: str, error_text: str) -> ModelAttachReadFailure:
    """A source that raised ``error_type`` saying ``error_text``."""
    return ModelAttachReadFailure(error_type=error_type, error_text=error_text)


def find_dimension(
    verdict: ModelAttachGradingVerdict, name: str
) -> ModelRuntimeHealthDimension | None:
    """The one dimension ``name``, or None; a name that stands twice is refused."""
    found = [d for d in verdict.dimensions if d.name == name]
    assert len(found) <= 1, f"{len(found)} {name} dimensions in {verdict.dimensions}"
    return found[0] if found else None


def dimension_named(
    verdict: ModelAttachGradingVerdict, name: str
) -> ModelRuntimeHealthDimension:
    """The one dimension ``name``, which the verdict must carry."""
    found = find_dimension(verdict, name)
    assert found is not None, f"no {name} dimension in {verdict.dimensions}"
    return found


def grade_of(verdict: ModelAttachGradingVerdict, name: str) -> EnumAttachGrade:
    """The grade of the dimension ``name``, which the verdict must carry."""
    return EnumAttachGrade(dimension_named(verdict, name).status)


def detail_of(verdict: ModelAttachGradingVerdict, name: str) -> str:
    """The detail of the dimension ``name``, which the verdict must carry."""
    return dimension_named(verdict, name).detail


def broker_grade_of(verdict: ModelAttachGradingVerdict) -> EnumAttachGrade:
    """The worst grade among the broker dimensions the verdict carries."""
    grades = {d.status for d in verdict.dimensions if d.name in BROKER_DIMENSIONS}
    assert grades, f"no broker dimension in {verdict.dimensions}"
    for grade in (EnumAttachGrade.CRITICAL, EnumAttachGrade.DEGRADED):
        if grade.value in grades:
            return grade
    return EnumAttachGrade.HEALTHY


def broker_detail_of(verdict: ModelAttachGradingVerdict) -> str:
    """The details of the broker dimensions, one after the other."""
    return "; ".join(
        d.detail for d in verdict.dimensions if d.name in BROKER_DIMENSIONS
    )


def answered_deadline(
    status: ModelDispatchDeadlineStatus,
) -> ModelAttachGradingRequest:
    """A request whose deadline source answered ``status``."""
    return ModelAttachGradingRequest(
        deadline_reading=EnumAttachReading.ANSWERED, deadline_status=status
    )


def assert_broker(
    verdict: ModelAttachGradingVerdict, expected: dict[str, tuple[str, str]]
) -> None:
    """The broker dimensions are exactly ``expected``, name by name."""
    actual = {
        d.name: (d.status, d.detail)
        for d in verdict.dimensions
        if d.name in BROKER_DIMENSIONS
    }
    assert actual == expected, f"broker dimensions {actual} != {expected}"


def assert_gate(
    verdict: ModelAttachGradingVerdict,
    *,
    phase: str,
    excluded: tuple[str, ...] = (),
    **tuples: tuple[str, ...],
) -> None:
    """The gate's phase and every named tuple; a tuple not given is empty."""
    gate = verdict.gate
    assert gate.phase.value == phase, f"phase {gate.phase.value} != {phase}: {gate}"
    assert gate.ready is (phase == "attached"), f"ready {gate.ready}: {gate}"
    for name in GATE_TUPLES:
        actual = getattr(gate, name)
        assert actual == tuples.get(name, ()), f"{name} {actual}: {gate}"
    actual_excluded = tuple(e.contract_name for e in gate.excluded_contracts)
    assert actual_excluded == excluded, f"excluded {actual_excluded}: {gate}"


def projection(name: str, *topics: str) -> ModelProjectionContractRef:
    """A projection contract that must consume each of ``topics``."""
    return ModelProjectionContractRef(name=name, subscribe_topics=topics)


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


def registry(
    *groups: ModelExpectedGroup,
    listed: tuple[ModelExpectedGroup, ...],
    expected: tuple[ModelExpectedGroup, ...] | None = None,
) -> ModelAttachGradingRequest:
    """A live registry holding ``groups``; the broker lists those of ``listed``.

    ``expected`` are the derived groups, the live ones unless given.
    """
    ids = dict.fromkeys(g.effective_group_id for g in listed)
    return ModelAttachGradingRequest(
        expected_groups=groups if expected is None else expected,
        live_groups=groups,
        broker_groups=tuple(listing(group_id) for group_id in ids),
    )


def assert_covered(
    verdict: ModelAttachGradingVerdict,
    *,
    listed: int,
    groups: int,
    missing: tuple[ModelExpectedGroup, ...] = (),
) -> None:
    """The broker dimensions over a live registry of ``groups`` entries.

    A live group is named in the detail by its base id.
    """
    named = ", ".join(
        f"{g.topic} ({g.base_group_id}: {g.effective_group_id})" for g in missing
    )
    coverage = (
        (
            "DEGRADED",
            f"{len(missing)} subscribe topic(s) have no active consumer group: {named}",
        )
        if missing
        else ("HEALTHY", f"All {groups} expected consumer group(s) covered")
    )
    assert_broker(
        verdict,
        {
            "empty_consumer_groups": (
                "HEALTHY",
                f"All {listed} consumer groups active",
            ),
            "topic_coverage": coverage,
        },
    )


def assert_grades(
    verdict: ModelAttachGradingVerdict, whole: str, parts: dict[str, str]
) -> None:
    """The grade of each dimension and of the whole, exactly."""
    actual = {d.name: d.status for d in verdict.dimensions}
    assert actual == parts, f"part grades {actual} != {parts}"
    assert verdict.grade.value == whole, f"whole grade {verdict.grade.value} != {whole}"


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
        assert grade_of(verdict, "consumer_sync") is EnumAttachGrade.CRITICAL, (
            f"not-ready group not CRITICAL: {detail_of(verdict, 'consumer_sync')}"
        )
        assert verdict.grade is EnumAttachGrade.CRITICAL, detail_of(
            verdict, "consumer_sync"
        )
        assert "group-bad" in detail_of(verdict, "consumer_sync"), detail_of(
            verdict, "consumer_sync"
        )

    async def check_a_stall_inside_its_window_is_named_but_no_fault(self) -> None:
        """OMN-28647 AC1, OMN-22291: a stall inside its window is named but no fault."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(sync_group("group-held", stalled_seconds=200.0),)
            )
        )
        assert grade_of(verdict, "consumer_sync") is EnumAttachGrade.HEALTHY, (
            f"stall inside its window faulted: {detail_of(verdict, 'consumer_sync')}"
        )
        assert verdict.grade is EnumAttachGrade.HEALTHY, detail_of(
            verdict, "consumer_sync"
        )
        assert "group-held" in detail_of(verdict, "consumer_sync"), detail_of(
            verdict, "consumer_sync"
        )

    async def check_the_window_is_an_exact_limit(self) -> None:
        """Old code ModelConsumerSyncStatus.ready: not ready from a stall equal to the window."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(sync_group("group-a", stalled_seconds=WINDOW_SECONDS - 1),)
            )
        )
        assert grade_of(verdict, "consumer_sync") is EnumAttachGrade.HEALTHY, detail_of(
            verdict, "consumer_sync"
        )
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(sync_group("group-a", stalled_seconds=WINDOW_SECONDS),)
            )
        )
        assert grade_of(verdict, "consumer_sync") is EnumAttachGrade.CRITICAL, (
            f"stall equal to the window not CRITICAL: {verdict.dimensions}"
        )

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
        assert grade_of(verdict, "consumer_sync") is EnumAttachGrade.CRITICAL, (
            f"failed rejoin not CRITICAL: {detail_of(verdict, 'consumer_sync')}"
        )
        assert "group-r" in detail_of(verdict, "consumer_sync"), detail_of(
            verdict, "consumer_sync"
        )

    async def check_a_transport_that_cannot_answer_is_stated_and_not_failed(
        self,
    ) -> None:
        """OMN-28647 AC1, old code: a transport that cannot answer is stated, not failed."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_reading=EnumAttachReading.NOT_AVAILABLE,
                live_reading=EnumAttachReading.NOT_AVAILABLE,
                broker_reading=EnumAttachReading.NOT_AVAILABLE,
            )
        )
        assert verdict.grade is EnumAttachGrade.HEALTHY, (
            f"unanswering transport failed: {detail_of(verdict, 'consumer_sync')}"
        )
        assert grade_of(verdict, "consumer_sync") is EnumAttachGrade.HEALTHY, detail_of(
            verdict, "consumer_sync"
        )
        assert grade_of(verdict, "dispatch_deadline") is EnumAttachGrade.HEALTHY, (
            detail_of(verdict, "dispatch_deadline")
        )
        assert broker_grade_of(verdict) is EnumAttachGrade.HEALTHY, broker_detail_of(
            verdict
        )
        assert "not available" in detail_of(verdict, "consumer_sync"), detail_of(
            verdict, "consumer_sync"
        )
        assert "not available" in detail_of(verdict, "dispatch_deadline"), detail_of(
            verdict, "dispatch_deadline"
        )
        assert "skipped" in broker_detail_of(verdict), broker_detail_of(verdict)

    async def check_a_failed_sync_read_is_degraded(self) -> None:
        """OMN-28647 AC1: a failed read is DEGRADED and never HEALTHY."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_reading=EnumAttachReading.FAILED,
                sync_failure=failure("RuntimeError", "sync read failed"),
            )
        )
        assert grade_of(verdict, "consumer_sync") is EnumAttachGrade.DEGRADED, (
            f"failed sync read not DEGRADED: {detail_of(verdict, 'consumer_sync')}"
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, detail_of(
            verdict, "consumer_sync"
        )

    async def check_a_failed_deadline_read_is_degraded(self) -> None:
        """OMN-28647 AC1, OMN-19355: a failed read is DEGRADED and never HEALTHY."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                deadline_reading=EnumAttachReading.FAILED,
                deadline_failure=failure("RuntimeError", "deadline read failed"),
            )
        )
        assert grade_of(verdict, "dispatch_deadline") is EnumAttachGrade.DEGRADED, (
            f"failed deadline read not DEGRADED: {detail_of(verdict, 'dispatch_deadline')}"
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, detail_of(
            verdict, "dispatch_deadline"
        )

    async def check_a_failed_broker_read_is_degraded(self) -> None:
        """OMN-28647 AC1: a failed read is DEGRADED and never HEALTHY."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                broker_reading=EnumAttachReading.FAILED,
                broker_failure=failure("RuntimeError", "broker read failed"),
            )
        )
        assert broker_grade_of(verdict) is EnumAttachGrade.DEGRADED, (
            f"failed broker read not DEGRADED: {broker_detail_of(verdict)}"
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, broker_detail_of(verdict)

    async def check_the_worst_grade_wins(self) -> None:
        """OMN-28647 AC1: the worst grade wins."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(sync_group("group-bad", stalled_seconds=900.0),),
                deadline_reading=EnumAttachReading.FAILED,
                deadline_failure=failure("RuntimeError", "deadline read failed"),
            )
        )
        assert verdict.grade is EnumAttachGrade.CRITICAL, (
            f"worst grade lost: {detail_of(verdict, 'consumer_sync')}"
        )
        verdict = await self.grade(
            ModelAttachGradingRequest(
                deadline_reading=EnumAttachReading.ANSWERED,
                deadline_status=deadline(3),
                sync_reading=EnumAttachReading.FAILED,
                sync_failure=failure("RuntimeError", "sync read failed"),
            )
        )
        assert verdict.grade is EnumAttachGrade.CRITICAL, detail_of(
            verdict, "consumer_sync"
        )
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_reading=EnumAttachReading.FAILED,
                sync_failure=failure("RuntimeError", "sync read failed"),
            )
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, detail_of(
            verdict, "consumer_sync"
        )

    async def check_the_orphan_limit_is_an_exact_limit(self) -> None:
        """OMN-19355: CRITICAL at the orphan limit, DEGRADED under it."""
        verdict = await self.grade(answered_deadline(deadline(0)))
        assert grade_of(verdict, "dispatch_deadline") is EnumAttachGrade.HEALTHY, (
            detail_of(verdict, "dispatch_deadline")
        )
        verdict = await self.grade(answered_deadline(deadline(2)))
        assert grade_of(verdict, "dispatch_deadline") is EnumAttachGrade.DEGRADED, (
            detail_of(verdict, "dispatch_deadline")
        )
        verdict = await self.grade(answered_deadline(deadline(3)))
        assert grade_of(verdict, "dispatch_deadline") is EnumAttachGrade.CRITICAL, (
            f"orphan limit not CRITICAL: {detail_of(verdict, 'dispatch_deadline')}"
        )

    async def check_orphans_past_the_grace_do_not_degrade(self) -> None:
        """OMN-20464: an orphan past its grace counts toward the limit but no longer degrades."""
        verdict = await self.grade(answered_deadline(deadline(2, degrading=0)))
        assert grade_of(verdict, "dispatch_deadline") is EnumAttachGrade.HEALTHY, (
            f"orphan past grace degrades: {detail_of(verdict, 'dispatch_deadline')}"
        )
        verdict = await self.grade(answered_deadline(deadline(3, degrading=0)))
        assert grade_of(verdict, "dispatch_deadline") is EnumAttachGrade.CRITICAL, (
            detail_of(verdict, "dispatch_deadline")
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
        assert broker_grade_of(verdict) is EnumAttachGrade.DEGRADED, (
            f"empty group not DEGRADED: {broker_detail_of(verdict)}"
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, broker_detail_of(verdict)
        assert "topic-0" in broker_detail_of(verdict), broker_detail_of(verdict)
        expected, listed = covered(1, "STABLE")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=expected,
                broker_groups=listed,
            )
        )
        assert broker_grade_of(verdict) is EnumAttachGrade.HEALTHY, broker_detail_of(
            verdict
        )

    async def check_more_than_ten_uncovered_topics_is_critical(self) -> None:
        """Old code topic coverage: more than ten uncovered topics is CRITICAL."""
        expected, _ = covered(10, "STABLE")
        verdict = await self.grade(ModelAttachGradingRequest(expected_groups=expected))
        assert broker_grade_of(verdict) is EnumAttachGrade.DEGRADED, broker_detail_of(
            verdict
        )
        expected, _ = covered(11, "STABLE")
        verdict = await self.grade(ModelAttachGradingRequest(expected_groups=expected))
        assert broker_grade_of(verdict) is EnumAttachGrade.CRITICAL, (
            f"eleven uncovered not CRITICAL: {broker_detail_of(verdict)}"
        )

    async def check_a_contract_waiting_for_its_first_record_is_never_missing(
        self,
    ) -> None:
        """OMN-28647 AC1, OMN-21629, OMN-26316: a contract waiting for its first record is never missing."""
        expected, listed = covered(1, "STABLE")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=expected,
                live_groups=expected,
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
        assert grade_of(verdict, "projection_attachment") is EnumAttachGrade.HEALTHY, (
            f"waiting projection missing: {detail_of(verdict, 'projection_attachment')}"
        )
        assert verdict.grade is EnumAttachGrade.HEALTHY, detail_of(
            verdict, "projection_attachment"
        )
        assert "idle-one" not in detail_of(verdict, "projection_attachment"), detail_of(
            verdict, "projection_attachment"
        )
        assert verdict.gate.ready is True, verdict.gate
        assert "waiting" not in verdict.gate.pending_contracts, verdict.gate

    async def check_a_projection_that_is_not_waiting_is_missing(self) -> None:
        """Old code projection attachment (OMN-16994): a declared projection with no consumer is missing and named."""
        expected, listed = covered(1, "STABLE")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=expected,
                live_groups=expected,
                broker_groups=listed,
                projections=(projection("lost-one", "t-lost"),),
            )
        )
        assert grade_of(verdict, "projection_attachment") is EnumAttachGrade.DEGRADED, (
            f"lost projection not named: {detail_of(verdict, 'projection_attachment')}"
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, detail_of(
            verdict, "projection_attachment"
        )
        assert "lost-one" in detail_of(verdict, "projection_attachment"), detail_of(
            verdict, "projection_attachment"
        )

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
        assert verdict.gate.required_contracts == ("takes-command",), (
            f"required set wrong: {verdict.gate.required_contracts}"
        )

    async def check_a_required_contract_with_no_result_blocks(self) -> None:
        """OMN-17372: a required contract blocks readiness until it is attached."""
        verdict = await self.grade(ModelAttachGradingRequest(contracts=(facts("a"),)))
        assert verdict.gate.ready is False, f"no result read as ready: {verdict.gate}"
        assert verdict.gate.pending_contracts == ("a",), f"pending: {verdict.gate}"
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
        assert verdict.gate.ready is True, f"newest attempt lost: {verdict.gate}"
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
        assert verdict.gate.ready is False, f"tried contract hidden: {verdict.gate}"
        assert verdict.gate.failed_contracts == ("a",), verdict.gate

    async def check_expected_groups_stand_when_the_live_registry_is_empty(
        self,
    ) -> None:
        """Old code consumer coverage: with no live group, the expected groups are the ones covered."""
        first = expected_group("alpha", "topic-a")
        second = expected_group("beta", "topic-b")
        for reading in (EnumAttachReading.ANSWERED, EnumAttachReading.NOT_AVAILABLE):
            verdict = await self.grade(
                ModelAttachGradingRequest(
                    live_reading=reading, expected_groups=(first, second)
                )
            )
            assert_broker(
                verdict,
                {
                    "empty_consumer_groups": (
                        "HEALTHY",
                        "All 0 consumer groups active",
                    ),
                    "topic_coverage": ("DEGRADED", uncovered((first, second))),
                },
            )

    async def check_live_groups_are_the_coverage_set_when_there_are_any(self) -> None:
        """Old code consumer coverage and projection attachment (OMN-16994): two expected, one live."""
        first = expected_group("alpha", "topic-a")
        second = expected_group("beta", "topic-b")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=(first, second),
                live_groups=(first,),
                broker_groups=(listing(first.effective_group_id),),
                projections=(projection("beta", "topic-b"),),
            )
        )
        assert_broker(
            verdict,
            {
                "empty_consumer_groups": ("HEALTHY", "All 1 consumer groups active"),
                "topic_coverage": (
                    "HEALTHY",
                    "All 1 expected consumer group(s) covered",
                ),
            },
        )
        assert grade_of(verdict, "projection_attachment") is EnumAttachGrade.DEGRADED, (
            detail_of(verdict, "projection_attachment")
        )
        assert "beta" in detail_of(verdict, "projection_attachment")

    async def check_the_effective_group_id_is_the_one_compared(self) -> None:
        """Old code consumer coverage: the broker lists effective ids; a live group is named by its base id."""
        group = expected_group("alpha", "topic-a")
        assert group.base_group_id != group.effective_group_id
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=(group,),
                live_groups=(group,),
                broker_groups=(listing(group.effective_group_id),),
            )
        )
        assert broker_grade_of(verdict) is EnumAttachGrade.HEALTHY, broker_detail_of(
            verdict
        )
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=(group,),
                live_groups=(group,),
                broker_groups=(listing(group.base_group_id),),
            )
        )
        assert_broker(
            verdict,
            {
                "empty_consumer_groups": ("HEALTHY", "All 1 consumer groups active"),
                "topic_coverage": (
                    "DEGRADED",
                    "1 subscribe topic(s) have no active consumer group: "
                    f"topic-a ({group.base_group_id}: {group.effective_group_id})",
                ),
            },
        )

    async def check_each_broker_state_is_graded_in_its_own_dimension(self) -> None:
        """Old code consumer coverage: EMPTY, DEAD and UNKNOWN are not covering; absent is not Empty."""
        group = expected_group("alpha", "topic-a")
        for state in ("EMPTY", "DEAD", "UNKNOWN"):
            verdict = await self.grade(
                ModelAttachGradingRequest(
                    expected_groups=(group,),
                    broker_groups=(listing(group.effective_group_id, state),),
                )
            )
            assert_broker(
                verdict,
                {
                    "empty_consumer_groups": (
                        "DEGRADED",
                        "1/1 consumer groups are Empty",
                    ),
                    "topic_coverage": ("DEGRADED", uncovered((group,))),
                },
            )
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=(group,), broker_groups=(listing("other", "EMPTY"),)
            )
        )
        assert_broker(
            verdict,
            {
                "empty_consumer_groups": ("HEALTHY", "All 1 consumer groups active"),
                "topic_coverage": ("DEGRADED", uncovered((group,))),
            },
        )

    async def check_the_uncovered_detail_is_exact_at_ten_and_eleven(self) -> None:
        """Old code topic coverage: ten uncovered is DEGRADED, eleven CRITICAL, five are named."""
        for count, grade in ((10, "DEGRADED"), (11, "CRITICAL")):
            expected, _ = covered(count, "STABLE")
            verdict = await self.grade(
                ModelAttachGradingRequest(expected_groups=expected)
            )
            assert_broker(
                verdict,
                {
                    "empty_consumer_groups": (
                        "HEALTHY",
                        "All 0 consumer groups active",
                    ),
                    "topic_coverage": (grade, uncovered(expected)),
                },
            )

    async def check_an_unavailable_broker_says_why(self) -> None:
        """OMN-28647 AC1, old code: with expected groups, a broker that cannot answer is one stated dimension."""
        expected, _ = covered(2, "STABLE")
        for missing, detail in (
            (False, "No bootstrap_servers configured — consumer checks skipped"),
            (True, "confluent-kafka not installed — consumer checks skipped"),
        ):
            verdict = await self.grade(
                ModelAttachGradingRequest(
                    broker_reading=EnumAttachReading.NOT_AVAILABLE,
                    broker_client_missing=missing,
                    expected_groups=expected,
                )
            )
            assert_broker(verdict, {"consumer_coverage": ("HEALTHY", detail)})

    async def check_a_read_failure_is_carried_in_the_detail(self) -> None:
        """Old code evaluate_consumer_sync, evaluate_dispatch_deadline and coverage: the failure is the detail."""
        expected, _ = covered(1, "STABLE")
        for kind, text in (
            ("TimeoutError", "registry read timed out"),
            ("ConnectionError", "connection reset by peer"),
        ):
            verdict = await self.grade(
                ModelAttachGradingRequest(
                    sync_reading=EnumAttachReading.FAILED,
                    sync_failure=failure(kind, text),
                    deadline_reading=EnumAttachReading.FAILED,
                    deadline_failure=failure(kind, f"deadline: {text}"),
                    broker_reading=EnumAttachReading.FAILED,
                    broker_failure=failure(kind, text),
                    expected_groups=expected,
                )
            )
            assert (
                detail_of(verdict, "consumer_sync")
                == f"consumer-group sync could not be read: {text}"
            ), detail_of(verdict, "consumer_sync")
            assert (
                detail_of(verdict, "dispatch_deadline")
                == f"abandoned dispatches could not be read: deadline: {text}"
            ), detail_of(verdict, "dispatch_deadline")
            assert_broker(
                verdict,
                {"consumer_coverage": ("DEGRADED", f"Admin client error: {kind}")},
            )

    async def check_the_unchanged_details_are_exact(self) -> None:
        """Old code describe_consumer_sync and evaluate_dispatch_deadline: the detail strings."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_reading=EnumAttachReading.NOT_AVAILABLE,
                deadline_reading=EnumAttachReading.NOT_AVAILABLE,
            )
        )
        assert detail_of(verdict, "consumer_sync") == (
            "consumer-group sync reporting is not available on this transport"
        ), detail_of(verdict, "consumer_sync")
        assert detail_of(verdict, "dispatch_deadline") == (
            "per-dispatch deadline reporting is not available on this transport"
        ), detail_of(verdict, "dispatch_deadline")
        group = expected_group("alpha", "topic-a")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(sync_group(group.base_group_id),),
                deadline_reading=EnumAttachReading.ANSWERED,
                deadline_status=deadline(0),
            )
        )
        assert detail_of(verdict, "consumer_sync") == (
            "1 consumer group(s) in sync; max lag 0 record(s), last advance 0s ago"
        ), detail_of(verdict, "consumer_sync")
        assert detail_of(verdict, "dispatch_deadline") == (
            "0 abandoned dispatch(es) still running "
            "(limit 3, deadline 600s, 0 expired since start)"
        ), detail_of(verdict, "dispatch_deadline")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(sync_group(group.base_group_id, stalled_seconds=900.0),),
                deadline_reading=EnumAttachReading.ANSWERED,
                deadline_status=deadline(1),
            )
        )
        assert detail_of(verdict, "consumer_sync") == (
            "1 of 1 consumer group(s) out of sync: "
            f"{group.base_group_id} lag=16 stalled=900s of 600s window "
            "last_advance=900s reason=stalled_backlog_not_draining"
        ), detail_of(verdict, "consumer_sync")
        assert detail_of(verdict, "dispatch_deadline") == (
            "1 abandoned dispatch(es) still running "
            "(limit 3, deadline 600s, 1 expired since start): parked-record-0"
        ), detail_of(verdict, "dispatch_deadline")

    async def check_a_failed_rejoin_with_no_stall_is_critical(self) -> None:
        """Old code ModelConsumerSyncStatus.ready: a failed rejoin is not ready at zero stall."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(sync_group("group-z", last_rejoin_failed=True),)
            )
        )
        assert grade_of(verdict, "consumer_sync") is EnumAttachGrade.CRITICAL, (
            detail_of(verdict, "consumer_sync")
        )
        assert verdict.grade is EnumAttachGrade.CRITICAL
        assert "group-z" in detail_of(verdict, "consumer_sync")

    async def check_the_gate_before_any_result_is_wiring_in_progress(self) -> None:
        """OMN-17372: the gate is armed before any result; each required contract is pending."""
        verdict = await self.grade(
            ModelAttachGradingRequest(contracts=(facts("a"), facts("b")))
        )
        assert_gate(
            verdict,
            phase="wiring_in_progress",
            required_contracts=("a", "b"),
            pending_contracts=("a", "b"),
        )

    async def check_a_deferred_contract_blocks_only_when_it_was_tried(self) -> None:
        """OMN-17372, OMN-18087: a deferral never hides a contract that was tried and did not attach."""
        deferred = (exclusion("a", EnumContractAttachExclusionReason.DEMAND_DEFERRED),)
        for status, blocking in (
            (EnumContractAttachStatus.NOT_READY, "not_ready_contracts"),
            (EnumContractAttachStatus.FAILED, "failed_contracts"),
        ):
            verdict = await self.grade(
                ModelAttachGradingRequest(
                    contracts=(facts("a"),),
                    exclusions=deferred,
                    attempts=(attempt(("a", status)),),
                )
            )
            assert_gate(
                verdict,
                phase="blocked",
                required_contracts=("a",),
                **{blocking: ("a",)},
            )
        for attempts in ((), (attempt(("a", EnumContractAttachStatus.ATTACHED)),)):
            verdict = await self.grade(
                ModelAttachGradingRequest(
                    contracts=(facts("a"),), exclusions=deferred, attempts=attempts
                )
            )
            assert_gate(verdict, phase="attached", excluded=("a",))

    async def check_a_pending_contract_outranks_a_failed_one(self) -> None:
        """Old code ContractAttachReadinessGate.status: pending beside failed is wiring in progress."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=(facts("a"), facts("b")),
                attempts=(attempt(("a", EnumContractAttachStatus.FAILED)),),
            )
        )
        assert_gate(
            verdict,
            phase="wiring_in_progress",
            required_contracts=("a", "b"),
            failed_contracts=("a",),
            pending_contracts=("b",),
        )

    async def check_retries_move_a_deferred_contract_both_ways(self) -> None:
        """OMN-15215, OMN-18087: a later attach clears a failure and a later failure blocks again."""
        deferred = (exclusion("a", EnumContractAttachExclusionReason.DEMAND_DEFERRED),)
        failed = attempt(("a", EnumContractAttachStatus.FAILED))
        attached = attempt(("a", EnumContractAttachStatus.ATTACHED))
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=(facts("a"),),
                exclusions=deferred,
                attempts=(failed, attached),
            )
        )
        assert_gate(verdict, phase="attached", excluded=("a",))
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=(facts("a"),),
                exclusions=deferred,
                attempts=(attached, failed),
            )
        )
        assert_gate(
            verdict,
            phase="blocked",
            required_contracts=("a",),
            failed_contracts=("a",),
        )

    async def check_both_sources_of_exclusions_count(self) -> None:
        """OMN-17372, OMN-18087: the interleave's exclusions and the deferral's both leave the required set."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=(facts("a"), facts("b"), facts("c")),
                exclusions=(
                    exclusion("a", EnumContractAttachExclusionReason.DEMAND_DEFERRED),
                    exclusion("b", EnumContractAttachExclusionReason.NOT_WIRED),
                ),
            )
        )
        assert_gate(
            verdict,
            phase="wiring_in_progress",
            required_contracts=("c",),
            pending_contracts=("c",),
            excluded=("a", "b"),
        )

    async def check_edge_case_three_degraded_parts_stay_degraded(self) -> None:
        """OMN-28647 AC1: the worst grade wins; DEGRADED parts never add up to CRITICAL."""
        group = expected_group("alpha", "topic-a")
        both_reads = {
            "sync_reading": EnumAttachReading.FAILED,
            "sync_failure": failure("RuntimeError", "sync read failed"),
            "deadline_reading": EnumAttachReading.FAILED,
            "deadline_failure": failure("RuntimeError", "deadline read failed"),
        }
        three = await self.grade(
            ModelAttachGradingRequest.model_validate(
                {
                    **both_reads,
                    "live_reading": EnumAttachReading.NOT_AVAILABLE,
                    "broker_reading": EnumAttachReading.FAILED,
                    "broker_failure": failure("RuntimeError", "broker read failed"),
                }
            )
        )
        assert_grades(
            three,
            "DEGRADED",
            {
                "consumer_sync": "DEGRADED",
                "dispatch_deadline": "DEGRADED",
                "consumer_coverage": "DEGRADED",
                "projection_attachment": "HEALTHY",
            },
        )
        four = await self.grade(
            ModelAttachGradingRequest.model_validate(
                {
                    **both_reads,
                    "expected_groups": (group,),
                    "live_groups": (group,),
                    "broker_groups": (listing(group.effective_group_id, "EMPTY"),),
                    "projections": (projection("lost-one", "t-lost"),),
                }
            )
        )
        assert_grades(
            four,
            "DEGRADED",
            {
                "consumer_sync": "DEGRADED",
                "dispatch_deadline": "DEGRADED",
                "empty_consumer_groups": "DEGRADED",
                "topic_coverage": "DEGRADED",
                "projection_attachment": "DEGRADED",
            },
        )

    async def check_edge_case_critical_outlasts_a_bad_live_reading(self) -> None:
        """OMN-28647 AC1: the worst grade wins beside a failed or malformed live read."""
        uncovered_groups, _ = covered(11, "STABLE")
        criticals: tuple[dict[str, object], ...] = (
            {"sync_groups": (sync_group("group-bad", stalled_seconds=900.0),)},
            {
                "deadline_reading": EnumAttachReading.ANSWERED,
                "deadline_status": deadline(3),
            },
            {"expected_groups": uncovered_groups},
        )
        bad_live: tuple[dict[str, object], ...] = (
            {
                "live_reading": EnumAttachReading.FAILED,
                "live_failure": failure("TimeoutError", "registry read timed out"),
            },
            {
                "malformed": (
                    ModelMalformedEntry(
                        source=EnumReadingSource.LIVE,
                        index=0,
                        identity="group-lost",
                        detail="entry has no effective group id",
                    ),
                )
            },
        )
        for critical in criticals:
            for live in bad_live:
                verdict = await self.grade(
                    ModelAttachGradingRequest.model_validate({**critical, **live})
                )
                assert verdict.grade is EnumAttachGrade.CRITICAL, (
                    f"CRITICAL lowered beside a bad live read: {critical} {live}"
                )

    async def check_edge_case_a_projection_with_no_live_registry_is_stated(
        self,
    ) -> None:
        """OMN-28647 AC1: a transport that cannot answer is stated and not failed."""
        for reading in (EnumAttachReading.NOT_AVAILABLE, EnumAttachReading.ANSWERED):
            verdict = await self.grade(
                ModelAttachGradingRequest(
                    live_reading=reading,
                    broker_reading=EnumAttachReading.NOT_AVAILABLE,
                    projections=(projection("boot-one", "t-boot"),),
                )
            )
            actual = (
                grade_of(verdict, "projection_attachment").value,
                detail_of(verdict, "projection_attachment"),
                verdict.grade.value,
            )
            assert actual == (
                "HEALTHY",
                "no live subscription registry available — projection attachment "
                "UNKNOWN (not asserted healthy)",
                "HEALTHY",
            ), f"unobservable projection failed: {actual}"

    async def check_edge_case_a_retry_keeps_the_contracts_it_does_not_name(
        self,
    ) -> None:
        """OMN-15215: the retry loop reports only the contracts it retried."""
        contracts = (facts("a"), facts("b"), facts("c"))
        boot = attempt(
            ("a", EnumContractAttachStatus.ATTACHED),
            ("b", EnumContractAttachStatus.NOT_READY),
            ("c", EnumContractAttachStatus.FAILED),
        )
        retry_b = attempt(("b", EnumContractAttachStatus.ATTACHED))
        verdict = await self.grade(
            ModelAttachGradingRequest(contracts=contracts, attempts=(boot, retry_b))
        )
        assert_gate(
            verdict,
            phase="blocked",
            required_contracts=("a", "b", "c"),
            attached_contracts=("a", "b"),
            failed_contracts=("c",),
        )
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=contracts,
                attempts=(
                    boot,
                    retry_b,
                    attempt(),
                    attempt(("c", EnumContractAttachStatus.ATTACHED)),
                ),
            )
        )
        assert_gate(
            verdict,
            phase="attached",
            required_contracts=("a", "b", "c"),
            attached_contracts=("a", "b", "c"),
        )

    async def check_edge_case_one_unattached_beside_an_attached_one_blocks(
        self,
    ) -> None:
        """OMN-17372: every required contract must be attached, not some of them."""
        for status, blocking in (
            (EnumContractAttachStatus.NOT_READY, "not_ready_contracts"),
            (EnumContractAttachStatus.FAILED, "failed_contracts"),
        ):
            verdict = await self.grade(
                ModelAttachGradingRequest(
                    contracts=(facts("a"), facts("b")),
                    attempts=(
                        attempt(
                            ("a", EnumContractAttachStatus.ATTACHED),
                            ("b", status),
                        ),
                    ),
                )
            )
            assert_gate(
                verdict,
                phase="blocked",
                required_contracts=("a", "b"),
                attached_contracts=("a",),
                **{blocking: ("b",)},
            )

    async def check_edge_case_pending_outranks_not_ready(self) -> None:
        """Old code ContractAttachReadinessGate.status: pending beside not-ready is wiring in progress."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=(facts("a"), facts("b")),
                attempts=(attempt(("a", EnumContractAttachStatus.NOT_READY)),),
            )
        )
        assert_gate(
            verdict,
            phase="wiring_in_progress",
            required_contracts=("a", "b"),
            not_ready_contracts=("a",),
            pending_contracts=("b",),
        )

    async def check_edge_case_a_contract_that_is_not_required_never_blocks(
        self,
    ) -> None:
        """OMN-17372: the result of an event-only contract does not decide readiness."""
        for status in (
            EnumContractAttachStatus.FAILED,
            EnumContractAttachStatus.NOT_READY,
        ):
            verdict = await self.grade(
                ModelAttachGradingRequest(
                    contracts=(facts("a"), facts("e", topics=(EVENT_TOPIC,))),
                    exclusions=(
                        exclusion("e", EnumContractAttachExclusionReason.NOT_WIRED),
                    ),
                    attempts=(
                        attempt(
                            ("a", EnumContractAttachStatus.ATTACHED),
                            ("e", status),
                            ("unknown-one", status),
                        ),
                    ),
                )
            )
            assert_gate(
                verdict,
                phase="attached",
                required_contracts=("a",),
                attached_contracts=("a",),
            )

    async def check_edge_case_a_command_topic_beside_an_event_topic_is_enough(
        self,
    ) -> None:
        """OMN-17372: not every subscribed topic has to be a command."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=(facts("mixed", topics=(COMMAND_TOPIC, EVENT_TOPIC)),)
            )
        )
        assert_gate(
            verdict,
            phase="wiring_in_progress",
            required_contracts=("mixed",),
            pending_contracts=("mixed",),
        )

    async def check_edge_case_a_command_topic_listed_second_is_read(self) -> None:
        """OMN-17372: every subscribed topic is read, not only the first."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=(facts("mixed", topics=(EVENT_TOPIC, COMMAND_TOPIC)),)
            )
        )
        assert_gate(
            verdict,
            phase="wiring_in_progress",
            required_contracts=("mixed",),
            pending_contracts=("mixed",),
        )

    async def check_edge_case_a_contract_with_no_topic_is_not_required(self) -> None:
        """OMN-17372: a contract that subscribes nothing is never waited for."""
        verdict = await self.grade(
            ModelAttachGradingRequest(contracts=(facts("silent", topics=()),))
        )
        assert_gate(verdict, phase="attached")

    async def check_edge_case_an_intent_only_contract_is_not_required(self) -> None:
        """OMN-17372: an intent topic is not a command topic."""
        intent = ".".join(("onex", "intent", "demo", "store-it", "v1"))
        verdict = await self.grade(
            ModelAttachGradingRequest(contracts=(facts("intents", topics=(intent,)),))
        )
        assert_gate(verdict, phase="attached")

    async def check_edge_case_two_contracts_on_one_topic_are_each_covered(
        self,
    ) -> None:
        """Old code consumer coverage: a live group covers its own contract only."""
        alpha = expected_group("alpha", "topic-a")
        beta = expected_group("beta", "topic-a")
        for held, lost in ((alpha, beta), (beta, alpha)):
            verdict = await self.grade(registry(alpha, beta, listed=(held,)))
            assert_covered(verdict, listed=1, groups=2, missing=(lost,))

    async def check_edge_case_each_topic_of_one_contract_is_covered(self) -> None:
        """Old code consumer coverage: a live group covers its own topic only."""
        first = expected_group("alpha", "topic-a")
        second = expected_group("alpha", "topic-b")
        for held, lost in ((first, second), (second, first)):
            verdict = await self.grade(registry(first, second, listed=(held,)))
            assert_covered(verdict, listed=1, groups=2, missing=(lost,))

    async def check_edge_case_one_base_group_on_two_topics_is_two_entries(
        self,
    ) -> None:
        """Old code consumer coverage: the live registry is keyed by topic and base group."""
        first = expected_group("alpha", "topic-a")
        second = expected_group("alpha", "topic-b")
        verdict = await self.grade(registry(first, second, listed=(first, second)))
        assert_covered(verdict, listed=2, groups=2)

    async def check_edge_case_two_base_groups_on_one_topic_are_two_entries(
        self,
    ) -> None:
        """Old code consumer coverage: two groups on one topic are two entries."""
        alpha = expected_group("alpha", "topic-a")
        beta = expected_group("beta", "topic-a")
        verdict = await self.grade(registry(alpha, beta, listed=(alpha, beta)))
        assert_covered(verdict, listed=2, groups=2)

    async def check_edge_case_a_projection_with_one_idle_topic_is_still_missing(
        self,
    ) -> None:
        """OMN-21629: a projection is deferred only when every one of its topics waits."""
        group = expected_group("alpha", "topic-a")
        for idle, grade, detail in (
            (
                ("t-one",),
                "DEGRADED",
                "1/1 declared projection(s) have no attached consumer and persist "
                "nothing: two-topics",
            ),
            (("t-one", "t-two"), "HEALTHY", "All 0 declared projection(s) attached"),
        ):
            verdict = await self.grade(
                ModelAttachGradingRequest(
                    expected_groups=(group,),
                    live_groups=(group,),
                    broker_groups=(listing(group.effective_group_id),),
                    projections=(projection("two-topics", "t-one", "t-two"),),
                    idle_topics=idle,
                )
            )
            actual = (
                grade_of(verdict, "projection_attachment").value,
                detail_of(verdict, "projection_attachment"),
            )
            assert actual == (grade, detail), f"idle {idle} graded {actual}"

    async def check_edge_case_a_failed_read_with_no_text_is_degraded(self) -> None:
        """OMN-28647 AC1: an exception may carry no text, as TimeoutError() does."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_reading=EnumAttachReading.FAILED,
                sync_failure=failure("TimeoutError", ""),
                deadline_reading=EnumAttachReading.FAILED,
                deadline_failure=failure("TimeoutError", ""),
            )
        )
        actual = tuple(
            (grade_of(verdict, name).value, detail_of(verdict, name))
            for name in ("consumer_sync", "dispatch_deadline")
        )
        assert actual == (
            ("DEGRADED", "consumer-group sync could not be read: "),
            ("DEGRADED", "abandoned dispatches could not be read: "),
        ), f"textless failure graded {actual}"

    async def check_edge_case_a_live_group_named_by_its_base_id_is_compared(
        self,
    ) -> None:
        """Old code EventBusInmemory.get_consumer_groups: the effective id is the base id."""
        derived = expected_group("alpha", "topic-a")
        plain = derived.model_copy(update={"effective_group_id": derived.base_group_id})
        for listed, missing in (((plain,), ()), ((), (plain,))):
            verdict = await self.grade(
                registry(plain, listed=listed, expected=(derived,))
            )
            assert_covered(verdict, listed=len(listed), groups=1, missing=missing)

    async def check_edge_case_the_live_id_stands_when_it_differs_from_the_derived_one(
        self,
    ) -> None:
        """Old code EventBusKafka.get_consumer_groups: the bus may shorten or namespace an id."""
        derived = expected_group("alpha", "topic-a")
        live = derived.model_copy(
            update={"effective_group_id": f"ns.{derived.effective_group_id}"}
        )
        for listed, missing in ((live, ()), (derived, (live,))):
            verdict = await self.grade(
                ModelAttachGradingRequest(
                    expected_groups=(derived,),
                    live_groups=(live,),
                    broker_groups=(listing(listed.effective_group_id),),
                )
            )
            assert_covered(verdict, listed=1, groups=1, missing=missing)

    async def check_edge_case_two_entries_may_share_one_live_id(self) -> None:
        """Old code EventBusKafka._resolve_effective_group_id: a pre-scoped id resolves to the same one."""
        derived = expected_group("alpha", "topic-a")
        scoped = derived.model_copy(
            update={"base_group_id": f"{derived.base_group_id}.__t.topic-a"}
        )
        for listed, missing in (((derived,), ()), ((), (derived, scoped))):
            verdict = await self.grade(
                registry(derived, scoped, listed=listed, expected=(derived,))
            )
            assert_covered(verdict, listed=len(listed), groups=2, missing=missing)

    async def check_edge_case_a_projection_with_one_unattached_topic_is_unattached(
        self,
    ) -> None:
        """Old code split_unattached (OMN-16994): one topic with no consumer makes a projection unattached."""
        alpha = expected_group("alpha", "topic-a")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=(alpha,),
                live_groups=(alpha,),
                broker_groups=(listing(alpha.effective_group_id),),
                projections=(projection("half-one", "topic-a", "t-lost"),),
            )
        )
        assert grade_of(verdict, "projection_attachment") is EnumAttachGrade.DEGRADED, (
            detail_of(verdict, "projection_attachment")
        )
        assert detail_of(verdict, "projection_attachment") == (
            "1/1 declared projection(s) have no attached consumer and persist nothing: half-one"
        ), detail_of(verdict, "projection_attachment")

    async def check_edge_case_one_attached_and_one_idle_topic_is_unattached(
        self,
    ) -> None:
        """Old code projection attachment (OMN-21629): what it says today for one attached and one idle topic."""
        alpha = expected_group("alpha", "topic-a")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=(alpha,),
                live_groups=(alpha,),
                broker_groups=(listing(alpha.effective_group_id),),
                projections=(projection("half-idle", "topic-a", "t-idle"),),
                idle_topics=("t-idle",),
            )
        )
        actual = (
            grade_of(verdict, "projection_attachment").value,
            detail_of(verdict, "projection_attachment"),
        )
        assert actual == (
            "DEGRADED",
            "1/1 declared projection(s) have no attached consumer and persist nothing: "
            "half-idle",
        ), f"one attached and one idle topic graded {actual}"

    async def check_edge_case_critical_outlasts_two_degraded_parts(self) -> None:
        """OMN-28647 AC1: the worst grade wins; CRITICAL stands beside two DEGRADED parts."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(sync_group("group-bad", stalled_seconds=900.0),),
                deadline_reading=EnumAttachReading.FAILED,
                deadline_failure=failure("RuntimeError", "deadline read failed"),
                broker_reading=EnumAttachReading.FAILED,
                broker_failure=failure("RuntimeError", "broker read failed"),
            )
        )
        assert grade_of(verdict, "consumer_sync") is EnumAttachGrade.CRITICAL, (
            "two DEGRADED parts lowered CRITICAL"
        )
        assert grade_of(verdict, "dispatch_deadline") is EnumAttachGrade.DEGRADED, (
            "two DEGRADED parts lowered CRITICAL"
        )
        assert grade_of(verdict, "consumer_coverage") is EnumAttachGrade.DEGRADED, (
            "two DEGRADED parts lowered CRITICAL"
        )
        assert verdict.grade is EnumAttachGrade.CRITICAL, (
            "two DEGRADED parts lowered CRITICAL"
        )

    async def check_edge_case_critical_outlasts_attachment_that_is_not_ready(
        self,
    ) -> None:
        """OMN-28647 AC1: the worst grade wins; attachment that is not ready never lowers it."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=(facts("a"),),
                attempts=(attempt(("a", EnumContractAttachStatus.FAILED)),),
                sync_groups=(sync_group("group-bad", stalled_seconds=900.0),),
            )
        )
        assert verdict.gate.ready is False, "not-ready attachment lowered CRITICAL"
        assert verdict.grade is EnumAttachGrade.CRITICAL, (
            "not-ready attachment lowered CRITICAL"
        )

    async def check_the_gate_lists_are_sorted_whatever_order_the_request_gives(
        self,
    ) -> None:
        """OMN-28647 AC1: the gate's six lists are sorted by contract name."""
        outcomes = (
            ("z-attached", EnumContractAttachStatus.ATTACHED),
            ("y-not-ready", EnumContractAttachStatus.NOT_READY),
            ("x-failed", EnumContractAttachStatus.FAILED),
            ("c-attached", EnumContractAttachStatus.ATTACHED),
            ("b-not-ready", EnumContractAttachStatus.NOT_READY),
            ("a-failed", EnumContractAttachStatus.FAILED),
        )
        pending = ("w-pending", "d-pending")
        excluded = ("v-excluded", "e-excluded")
        names = (*(name for name, _ in outcomes), *pending, *excluded)
        verdict = await self.grade(
            ModelAttachGradingRequest(
                contracts=tuple(facts(name) for name in names),
                exclusions=tuple(
                    exclusion(name, EnumContractAttachExclusionReason.NOT_WIRED)
                    for name in excluded
                ),
                attempts=(attempt(*outcomes),),
            )
        )
        gate = verdict.gate
        for field, listed, wanted in (
            (
                "required_contracts",
                gate.required_contracts,
                (*(name for name, _ in outcomes), *pending),
            ),
            (
                "attached_contracts",
                gate.attached_contracts,
                ("z-attached", "c-attached"),
            ),
            (
                "not_ready_contracts",
                gate.not_ready_contracts,
                ("y-not-ready", "b-not-ready"),
            ),
            ("failed_contracts", gate.failed_contracts, ("x-failed", "a-failed")),
            ("pending_contracts", gate.pending_contracts, pending),
            (
                "excluded_contracts",
                tuple(e.contract_name for e in gate.excluded_contracts),
                excluded,
            ),
        ):
            assert listed == tuple(sorted(wanted)), f"{field} not sorted: {listed}"


class ConsumerAttachVerdictDifferenceChecks:
    """Where the old code does what the ticket's words forbid.

    Each check is red on the old code, green on the independent reference and
    red on a planted fault.
    """

    def __init__(self, grade: AttachGrading) -> None:
        self.grade = grade

    async def check_difference_a_malformed_sync_entry_is_a_failed_read(self) -> None:
        """OMN-28647 AC1: a failed read is DEGRADED and never HEALTHY. Boundary: one bad entry beside a good one."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                sync_groups=(sync_group("group-a"),),
                malformed=(
                    ModelMalformedEntry(
                        source=EnumReadingSource.SYNC,
                        index=1,
                        identity="group-lost",
                        detail="entry is not a sync status",
                    ),
                ),
            )
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, (
            f"malformed sync entry graded {verdict.grade}"
        )
        assert_named(verdict, "group-lost")

    async def check_difference_a_malformed_deadline_reading_is_a_failed_read(
        self,
    ) -> None:
        """OMN-28647 AC1: a failed read is DEGRADED and never HEALTHY. Boundary: the source answered, but not a status."""
        verdict = await self.grade(
            ModelAttachGradingRequest(
                deadline_reading=EnumAttachReading.ANSWERED,
                malformed=(
                    ModelMalformedEntry(
                        source=EnumReadingSource.DEADLINE,
                        index=0,
                        identity="deadline-reading",
                        detail="reading is not a deadline status",
                    ),
                ),
            )
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, (
            f"malformed deadline reading graded {verdict.grade}"
        )
        assert_named(verdict, "deadline-reading")

    async def check_difference_a_malformed_live_entry_is_a_failed_read(self) -> None:
        """OMN-28647 AC1: a failed read is DEGRADED and never HEALTHY. Boundary: every good entry is covered."""
        group = expected_group("alpha", "topic-a")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=(group,),
                live_groups=(group,),
                broker_groups=(listing(group.effective_group_id),),
                malformed=(
                    ModelMalformedEntry(
                        source=EnumReadingSource.LIVE,
                        index=1,
                        identity="group-lost",
                        detail="entry has no effective group id",
                    ),
                ),
            )
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, (
            f"malformed live entry graded {verdict.grade}"
        )
        assert_named(verdict, "group-lost")

    async def check_difference_a_failed_live_read_is_degraded(self) -> None:
        """OMN-28647 AC1: a failed read is DEGRADED and never HEALTHY. Boundary: the expected groups are all covered, with and without a pending attachment."""
        group = expected_group("alpha", "topic-a")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                live_reading=EnumAttachReading.FAILED,
                live_failure=failure("TimeoutError", "registry read timed out"),
                expected_groups=(group,),
                broker_groups=(listing(group.effective_group_id),),
            )
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, (
            f"failed live read graded {verdict.grade}"
        )
        assert_named(verdict, "TimeoutError")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                live_reading=EnumAttachReading.FAILED,
                live_failure=failure("TimeoutError", "registry read timed out"),
                expected_groups=(group,),
                broker_groups=(listing(group.effective_group_id),),
                contracts=(facts("a"),),
            )
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, (
            f"failed live read beside a pending attachment graded {verdict.grade}"
        )

    async def check_difference_a_waiting_contract_is_never_counted_missing(
        self,
    ) -> None:
        """OMN-28647 AC1: a contract waiting for its first record is never missing. Boundary: eleven waiting, no live group."""
        waiting, _ = covered(11, "STABLE")
        names = tuple(g.contract_name for g in waiting)
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=waiting,
                awaiting_first_request=names[:6],
                idle_topics=tuple(g.topic for g in waiting[6:]),
            )
        )
        assert verdict.grade is EnumAttachGrade.HEALTHY, (
            f"waiting contract counted missing: {broker_detail_of(verdict)}"
        )
        lost = expected_group("lost", "topic-lost")
        verdict = await self.grade(
            ModelAttachGradingRequest(
                expected_groups=(*waiting, lost),
                awaiting_first_request=names[:6],
                idle_topics=tuple(g.topic for g in waiting[6:]),
            )
        )
        assert verdict.grade is EnumAttachGrade.DEGRADED, (
            f"waiting contract counted missing: {broker_detail_of(verdict)}"
        )
        assert_named(verdict, "topic-lost")

    async def check_difference_a_malformed_entry_never_lowers_a_critical_grade(
        self,
    ) -> None:
        """OMN-28647 AC1: the worst grade wins. Boundary: one bad entry beside a CRITICAL part."""
        for source, critical in (
            (
                EnumReadingSource.SYNC,
                {"sync_groups": (sync_group("group-bad", stalled_seconds=900.0),)},
            ),
            (
                EnumReadingSource.SYNC,
                {
                    "deadline_reading": EnumAttachReading.ANSWERED,
                    "deadline_status": deadline(3),
                },
            ),
            (
                EnumReadingSource.DEADLINE,
                {
                    "sync_groups": (sync_group("group-bad", stalled_seconds=900.0),),
                    "deadline_reading": EnumAttachReading.ANSWERED,
                },
            ),
        ):
            entry = ModelMalformedEntry(
                source=source,
                index=0,
                identity="entry-lost",
                detail="entry cannot be understood",
            )
            verdict = await self.grade(
                ModelAttachGradingRequest.model_validate(
                    {**critical, "malformed": (entry,)}
                )
            )
            assert verdict.grade is EnumAttachGrade.CRITICAL, (
                f"malformed {source.value} entry lowered CRITICAL to {verdict.grade}"
            )


def assert_named(verdict: ModelAttachGradingVerdict, name: str) -> None:
    """``name`` stands in the detail of a dimension that is not HEALTHY."""
    faulted = [d.detail for d in verdict.dimensions if d.status != "HEALTHY"]
    assert any(name in detail for detail in faulted), f"{name} not named: {faulted}"
