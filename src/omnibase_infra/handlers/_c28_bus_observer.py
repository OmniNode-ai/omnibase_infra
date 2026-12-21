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
import os
import subprocess
import time
import urllib.request
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from typing import IO

from omnibase_infra.handlers._c28_bus_grading import (
    add_check,
    grade_cursor,
    grade_kinds,
    is_int,
)
from omnibase_infra.handlers._c28_bus_kafka import (
    ConsumerFlowBusKafka,
)
from omnibase_infra.handlers._c28_bus_lane import (
    ConsumerFlowBusLane,
    lane_environment,
    observe_bus_lane,
)
from omnibase_infra.models.model_c28_bus_access import ModelC28BusAccess
from omnibase_infra.nodes.node_board_probe_effect.handlers._consumer_flow_constants import (
    APPLIED_TOPIC,
    LIVE_WINDOW_SQL,
    SEAM_DLQ,
)
from omnibase_infra.nodes.node_board_probe_effect.handlers._error_consumer_flow_input import (
    ConsumerFlowInputError,
)
from omnibase_infra.nodes.node_board_probe_effect.models import (
    EnumBoardCheckId,
    EnumBoardCheckSurfaceClass,
    EnumBoardProbeOutcome,
    ModelBoardProbeResult,
)
from omnibase_infra.nodes.node_board_probe_effect.models.model_consumer_flow_check import (
    ModelConsumerFlowCheck,
)
from omnibase_infra.nodes.node_board_probe_effect.models.model_consumer_flow_observation import (
    ModelConsumerFlowObservation,
)
from omnibase_infra.nodes.node_board_probe_effect.models.model_consumer_flow_request import (
    ModelConsumerFlowRequest,
)
from omnibase_infra.nodes.node_board_probe_effect.models.typed_dict_consumer_flow import (
    TypedDictConsumerFlowBoot,
    TypedDictConsumerFlowInjection,
)
from omnibase_infra.nodes.node_board_probe_effect.protocols.protocol_consumer_flow_target import (
    ProtocolConsumerFlowTarget,
)

#: The clauses this access cannot take, named in every result it grades.
NOT_TAKEN_ON_BUS = ("negative",)
#: The setting that names the analytics database login in the runtime's environment.
ANALYTICS_DSN_SETTING = "OMNIDASH_ANALYTICS_DB_URL"


def analytics_live_groups(
    env: Mapping[str, str], access: ModelC28BusAccess
) -> Callable[[], list[str]]:
    """A reader of the consumer groups with a window in the last ten minutes."""

    def read() -> list[str]:
        dsn = env.get(ANALYTICS_DSN_SETTING, "")
        if not dsn:
            raise ConsumerFlowInputError(
                f"the analytics database login {ANALYTICS_DSN_SETTING} is not in the environment"
            )
        import psycopg2

        try:
            conn = psycopg2.connect(
                dsn,
                connect_timeout=access.database_connect_timeout_seconds,
                options=f"-c statement_timeout={access.database_statement_timeout_ms}",
            )
            try:
                with conn.cursor() as cursor:
                    cursor.execute(LIVE_WINDOW_SQL)
                    return [str(row[0]) for row in cursor.fetchall()]
            finally:
                conn.close()
        except psycopg2.Error as exc:
            raise ConsumerFlowInputError(
                f"analytics read failed: {type(exc).__name__}"
            ) from exc

    return read


def grade_boot_bus(
    rec: list[ModelConsumerFlowCheck], boot: TypedDictConsumerFlowBoot
) -> None:
    """The boot clause from the bus alone: the applied topic advances and the seam dead-letters the marked payload."""
    before, after = boot.get("applied_hwm_before"), boot.get("applied_hwm_after")
    add_check(
        rec,
        "boot",
        "applied_event_on_this_boot",
        isinstance(before, int) and isinstance(after, int) and after > before,
        f"{APPLIED_TOPIC} high-watermark {before} -> {after} over "
        f"{boot.get('applied_window_seconds')}s, before this probe published anything",
    )
    natural = boot.get("natural_dead_letters")
    add_check(
        rec,
        "boot",
        "zero_natural_seam_dead_letters_in_the_window",
        natural == 0,
        f"{SEAM_DLQ} messages from the start of the run to just before the injection: "
        f"{natural} {boot.get('natural_dead_letters_first') or ''}",
    )
    inj: TypedDictConsumerFlowInjection = boot.get("injection") or {}
    add_check(
        rec,
        "boot",
        "injected_payload_published",
        is_int(inj.get("offset")),
        f"offset {inj.get('offset')} on {APPLIED_TOPIC}, correlation {inj.get('correlation_id')}"
        + (f"; {inj['publish_error']}" if inj.get("publish_error") else ""),
    )
    dlq_copies = inj.get("dlq_copies")
    add_check(
        rec,
        "boot",
        "injected_marker_durably_on_the_dlq",
        is_int(dlq_copies) and dlq_copies > 0,
        f"{SEAM_DLQ} messages carrying the marker: {dlq_copies}",
    )


def grade_consumer_flow_bus(
    request: ModelConsumerFlowRequest, observation: ModelConsumerFlowObservation
) -> ModelBoardProbeResult:
    """Grade the clauses the bus access takes; unreadable or empty is indeterminate."""
    checks: list[ModelConsumerFlowCheck] = []
    if not observation.read_ok:
        outcome = EnumBoardProbeOutcome.INDETERMINATE
        reasons: tuple[str, ...] = (
            f"consumer flow unreadable: {observation.read_error}",
        )
    else:
        grade_kinds(checks, observation.kinds.get("samples") or [])
        grade_cursor(checks, observation.cursor)
        grade_boot_bus(checks, observation.boot)
        failures = tuple(
            f"{c.clause}/{c.name}: {c.evidence}" for c in checks if not c.ok
        )
        outcome = EnumBoardProbeOutcome.FAIL if failures else EnumBoardProbeOutcome.PASS
        reasons = failures or (
            f"all {len(checks)} consumer-flow checks held; "
            f"not taken by bus lane access: {', '.join(NOT_TAKEN_ON_BUS)}",
        )
    return ModelBoardProbeResult(
        check_id=EnumBoardCheckId.CONSUMER_FLOW,
        surface_class=EnumBoardCheckSurfaceClass.LAB_HARDWARE,
        subject=request.subject_lane,
        outcome=outcome,
        reasons=reasons,
        evidence_items=tuple(f"{c.clause}/{c.name}: {c.evidence}" for c in checks),
        observed_at=observation.observed_at,
    )


class ConsumerFlowBusObserver(ProtocolConsumerFlowTarget):
    """Collect one lane over HTTP, the bus and the analytics database, off the event loop."""

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        access: ModelC28BusAccess | None = None,
        kafka: ConsumerFlowBusKafka | None = None,
        live_groups_reader: Callable[[], list[str]] | None = None,
        urlopen: Callable[
            ..., AbstractContextManager[IO[bytes]]
        ] = urllib.request.urlopen,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._env: Mapping[str, str] = os.environ if env is None else env
        self._access = access or ModelC28BusAccess()
        self._kafka = kafka
        self._live_groups_reader = live_groups_reader
        self._urlopen = urlopen
        self._sleep = sleep
        self._monotonic = monotonic

    async def observe(
        self, request: ModelConsumerFlowRequest
    ) -> ModelConsumerFlowObservation:
        """Return an unreadable observation for every input or transport failure."""
        return await asyncio.to_thread(self._observe, request)

    def _observe(
        self, request: ModelConsumerFlowRequest
    ) -> ModelConsumerFlowObservation:
        try:
            lane = ConsumerFlowBusLane(
                base_url=request.base_url,
                environment=lane_environment(request.compose_project),
                kafka=self._kafka or ConsumerFlowBusKafka(self._env, self._access),
                access=self._access,
                live_groups_reader=self._live_groups_reader
                or analytics_live_groups(self._env, self._access),
                urlopen=self._urlopen,
                sleep=self._sleep,
                monotonic=self._monotonic,
            )
            collected = observe_bus_lane(
                lane,
                samples=request.samples,
                interval=request.sample_interval,
                injection_wait=request.injection_wait,
            )
            return ModelConsumerFlowObservation(read_ok=True, **collected)
        except (
            ConsumerFlowInputError,
            OSError,
            subprocess.SubprocessError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
        ) as exc:
            return ModelConsumerFlowObservation(
                read_ok=False, read_error=f"{type(exc).__name__}: {exc}"
            )
