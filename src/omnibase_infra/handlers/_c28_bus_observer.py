# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Observe and grade C28 over HTTP, the bus and the analytics database (OMN-28024).

The lab dev bus runs the check from a pod with no container runtime socket. This observer takes
the three clauses that need a lane and no checkout (kinds, cursor, boot) from the reads the
docker target makes through containers. The fourth clause grades a checkout's tests, which a
pod has not, so it is named in the result as not taken and is never graded as held.
"""

from __future__ import annotations

import asyncio
import subprocess
import time
from collections.abc import Callable
from typing import Literal

from omnibase_infra.handlers._c28_bus_grading import (
    add_check,
    grade_cursor,
    grade_kinds,
    is_int,
)
from omnibase_infra.handlers._c28_bus_lane import (
    ConsumerFlowBusLane,
    lane_environment,
    observe_bus_lane,
)
from omnibase_infra.handlers._error_c28_lane_input import C28LaneInputError
from omnibase_infra.models.model_c28_bus_access import ModelC28BusAccess
from omnibase_infra.models.model_c28_lane_check import ModelC28LaneCheck
from omnibase_infra.models.model_c28_lane_grade import ModelC28LaneGrade
from omnibase_infra.models.model_c28_lane_observation import ModelC28LaneObservation
from omnibase_infra.models.model_c28_lane_readers import ModelC28LaneReaders
from omnibase_infra.models.model_c28_lane_request import ModelC28LaneRequest
from omnibase_infra.models.model_c28_lane_settings import ModelC28LaneSettings
from omnibase_infra.models.typed_dict_c28_lane import (
    TypedDictC28LaneBoot,
    TypedDictC28LaneInjection,
)

#: The clauses this access cannot take, named in every result it grades.
NOT_TAKEN_ON_BUS = ("negative",)


def grade_boot_bus(
    rec: list[ModelC28LaneCheck],
    boot: TypedDictC28LaneBoot,
    settings: ModelC28LaneSettings,
) -> None:
    """The boot clause from the bus alone: the applied topic advances and the seam dead-letters the marked payload."""
    before, after = boot.get("applied_hwm_before"), boot.get("applied_hwm_after")
    add_check(
        rec,
        "boot",
        "applied_event_on_this_boot",
        isinstance(before, int) and isinstance(after, int) and after > before,
        f"{settings.applied_topic} high-watermark {before} -> {after} over "
        f"{boot.get('applied_window_seconds')}s, before this probe published anything",
    )
    natural = boot.get("natural_dead_letters")
    add_check(
        rec,
        "boot",
        "zero_natural_seam_dead_letters_in_the_window",
        natural == 0,
        f"{settings.seam_dlq_topic} messages from the start of the run to just before the injection: "
        f"{natural} {boot.get('natural_dead_letters_first') or ''}",
    )
    inj: TypedDictC28LaneInjection = boot.get("injection") or {}
    add_check(
        rec,
        "boot",
        "injected_payload_published",
        is_int(inj.get("offset")),
        f"offset {inj.get('offset')} on {settings.applied_topic}, correlation {inj.get('correlation_id')}"
        + (f"; {inj['publish_error']}" if inj.get("publish_error") else ""),
    )
    dlq_copies = inj.get("dlq_copies")
    add_check(
        rec,
        "boot",
        "injected_marker_durably_on_the_dlq",
        is_int(dlq_copies) and dlq_copies > 0,
        f"{settings.seam_dlq_topic} messages carrying the marker: {dlq_copies}",
    )


def grade_consumer_flow_bus(
    observation: ModelC28LaneObservation, settings: ModelC28LaneSettings
) -> ModelC28LaneGrade:
    """Grade the clauses the bus access takes; unreadable or empty is indeterminate."""
    checks: list[ModelC28LaneCheck] = []
    outcome: Literal["pass", "fail", "indeterminate"]
    if not observation.read_ok:
        outcome = "indeterminate"
        reasons: tuple[str, ...] = (
            f"consumer flow unreadable: {observation.read_error}",
        )
    else:
        grade_kinds(checks, observation.kinds.get("samples") or [], settings.kinds)
        grade_cursor(checks, observation.cursor)
        grade_boot_bus(checks, observation.boot, settings)
        failures = tuple(
            f"{c.clause}/{c.name}: {c.evidence}" for c in checks if not c.ok
        )
        outcome = "fail" if failures else "pass"
        reasons = failures or (
            f"all {len(checks)} consumer-flow checks held; "
            f"not taken by bus lane access: {', '.join(NOT_TAKEN_ON_BUS)}",
        )
    return ModelC28LaneGrade(
        outcome=outcome,
        reasons=reasons,
        evidence_items=tuple(f"{c.clause}/{c.name}: {c.evidence}" for c in checks),
        observed_at=observation.observed_at,
    )


class ConsumerFlowBusObserver:
    """Collect one lane through the runtime's three readers, off the event loop."""

    def __init__(
        self,
        *,
        readers: ModelC28LaneReaders,
        access: ModelC28BusAccess | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._readers = readers
        self._access = access or ModelC28BusAccess()
        self._sleep = sleep
        self._monotonic = monotonic

    async def observe(self, request: ModelC28LaneRequest) -> ModelC28LaneObservation:
        """Return an unreadable observation for every input or transport failure."""
        return await asyncio.to_thread(self._observe, request)

    def _observe(self, request: ModelC28LaneRequest) -> ModelC28LaneObservation:
        try:
            lane = ConsumerFlowBusLane(
                base_url=request.base_url,
                environment=lane_environment(request.compose_project),
                kafka=self._readers.bus,
                exposure=self._readers.exposure,
                live_groups_reader=self._readers.groups,
                access=self._access,
                settings=self._readers.settings,
                sleep=self._sleep,
                monotonic=self._monotonic,
            )
            collected = observe_bus_lane(
                lane,
                samples=request.samples,
                interval=request.sample_interval,
                injection_wait=request.injection_wait,
            )
            return ModelC28LaneObservation(read_ok=True, **collected)
        except (
            C28LaneInputError,
            OSError,
            subprocess.SubprocessError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
        ) as exc:
            return ModelC28LaneObservation(
                read_ok=False, read_error=f"{type(exc).__name__}: {exc}"
            )
