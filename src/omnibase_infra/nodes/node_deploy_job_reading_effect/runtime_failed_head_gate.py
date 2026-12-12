# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy agent's idle builds skip a dev head whose last roll failed (OMN-26493).

The deploy agent loads this by file path (``load_dev_boot_guard``), like the node's other
host composition roots, and imports nothing from ``deploy_agent``: the agent hands in
itself and the ledger writer, and every read goes through its own idle seams.

WHY THIS EXISTS
---------------
Between 2026-11-16 and 2026-11-23 seven failed dev jobs rebuilt an omnibase_infra head that
an earlier job had already failed to boot (7b25f0ff three times: 5623655f, 8648de6f,
a9ecbe18). Idle restore (``agent/idle-restore``, once an hour on a lane that is down) and
idle converge (``agent/idle-converge``) build the dev head at the tracking ref, so a head that
failed a deterministic check fails the same way again, and each failed roll recreates the
runtime and leaves it unhealthy until the guard restores the rollback image (median 57
minutes over 29 rolls).

THE RULE
--------
An idle build is refused when the newest terminal dev job ended ``failed``, recorded the
infra commit it built (the same read as ``runtime_post_failure_converge``), that commit is
the dev head the build would stage, every sibling tip the failed build staged is still the
tip now (see below), and its error names one of the verdict classes in
:class:`EnumFailedHeadVerdictClass` (``[runtime_degraded]``, ``[http_error]``,
``[probe_unreachable]``, ``BOOT FAILED``, ``compose up timed out``). A newer head is a
different head, so it is built. A failure with no recorded class, no recorded source or a
passed job after it refuses nothing. A request a lane or the operator signed never reaches
this rule: only ``agent/idle-restore`` and ``agent/idle-converge`` do.

The overdue dev merge build (``agent/overdue-dev-merge-build``) is gated by the same rule: on
2026-12-03 it rebuilt omnibase_infra 827468d2 three times (jobs 0be463c3, 72a2e408, 1479766c)
because the overdue decision waits only for a failed job accepted after the merge. It reaches
the rule from ``runtime_deploy_job_reading._request_overdue_builds`` before it sends a request.

A head is judged by the infra head plus the omnimarket tip the failed build staged: the job
record keeps the sibling commits of its build (``sibling_refs``), so an omnimarket move the
build did not carry is a different head and is built. A record with no sibling refs (written
before the agent kept them) or a tip that is unread counts as the same head.

ONE LEDGER ROW PER HEAD, AND HOW IT SURVIVES A RESTART
------------------------------------------------------
The need is derived on every check from the agent's job records, which are the durable
record. The first refusal of a head writes one build decision row (``src=build-decision``,
``result=refused``, ``reason=failed_head``, ``job=<failed job>``, ``verdict_class=<class>``)
through ``runtime_deploy_job_reading._emit``, whose key (repository, head, result, reason) is
held in the agent's state directory and marked before the append: the second refusal, the
other idle path's refusal and a refusal after a restart find the key and write nothing.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Final

from omnibase_infra.enums.enum_failed_head_verdict_class import (
    EnumFailedHeadVerdictClass,
)
from omnibase_infra.models.model_failed_head_refusal import ModelFailedHeadRefusal
from omnibase_infra.models.model_job_record import ModelJobRecord
from omnibase_infra.nodes.node_deploy_job_reading_effect.runtime_post_failure_converge import (
    DEV_LANE,
    dev_lane_is_pinned,
    failed_dev_job,
    latest_terminal_dev_job,
    same_revision,
)
from omnibase_infra.protocols.protocol_command import ProtocolCommand
from omnibase_infra.protocols.protocol_post_failure_host import (
    ProtocolPostFailureHost,
)

logger = logging.getLogger(__name__)

#: The ``requested_by`` of the idle builds (``idle_converge.IDLE_RESTORE_REQUESTER``,
#: ``IDLE_CONVERGE_REQUESTER`` and ``IDLE_CONVERGE_RELEASED_REQUESTER``); the agent's tests hold the spellings together.
IDLE_REQUESTERS: Final = frozenset(
    {"agent/idle-restore", "agent/idle-converge", "agent/idle-converge-released"}
)

#: The ``requested_by`` of the overdue dev merge build (``coalesce.OVERDUE_BUILD_REQUESTER``).
OVERDUE_REQUESTER: Final = "agent/overdue-dev-merge-build"

#: Every requester this rule gates; a request a lane or the operator signed is none of them.
GATED_REQUESTERS: Final = IDLE_REQUESTERS.union({OVERDUE_REQUESTER})

#: The builds that follow a dev merge; the restore of a lane that is down follows none.
FOLLOW_REQUESTERS: Final = GATED_REQUESTERS - {"agent/idle-restore"}


#: The siblings whose staged tip is part of a head's identity.
SIBLING_REPOSITORIES: Final = ("omnimarket",)

#: The repository whose dev head every idle build stages at the tracking ref.
INFRA_REPOSITORY: Final = "omnibase_infra"

_VERDICT_CLASSES: Final = (
    (
        EnumFailedHeadVerdictClass.RUNTIME_DEGRADED,
        re.compile(r"\[runtime_degraded\]"),
    ),
    (EnumFailedHeadVerdictClass.HTTP_ERROR, re.compile(r"\[http_error\]")),
    (
        EnumFailedHeadVerdictClass.PROBE_UNREACHABLE,
        re.compile(r"\[probe_unreachable\]"),
    ),
    (EnumFailedHeadVerdictClass.BOOT_FAILED, re.compile(r"BOOT FAILED")),
    (
        EnumFailedHeadVerdictClass.COMPOSE_UP_TIMED_OUT,
        re.compile(r"compose up timed out"),
    ),
)


def verdict_class(errors: tuple[str, ...]) -> EnumFailedHeadVerdictClass | None:
    """The first recorded verdict class a failed job's errors name, or ``None``."""
    text = "\n".join(errors)
    return next(
        (found for found, pattern in _VERDICT_CLASSES if pattern.search(text)), None
    )


def _siblings_moved(job: ModelJobRecord, read_tip: Callable[[str], str | None]) -> bool:
    """Whether a sibling tip now differs from the one ``job`` staged; unrecorded or unread is not.

    A tip is read only for a sibling the job recorded.
    """
    for repository in SIBLING_REPOSITORIES:
        recorded = job.sibling_refs.get(repository)
        tip = read_tip(repository) if recorded is not None else None
        if recorded is not None and tip and not same_revision(tip, recorded):
            return True
    return False


def refusal(
    state_dir: Path, head: str, read_tip: Callable[[str], str | None] | None = None
) -> ModelFailedHeadRefusal | None:
    """Why a build of ``head`` is refused, read from the job records, or ``None``.

    ``read_tip`` reads a sibling's tip now; one that differs from what the failed job
    staged makes the head a different one.
    """
    job: ModelJobRecord | None = latest_terminal_dev_job(state_dir)
    failed = failed_dev_job(job)
    source = failed.sources.get(INFRA_REPOSITORY) if failed is not None else None
    found = verdict_class(job.errors) if job is not None else None
    if (
        job is None
        or source is None
        or found is None
        or not same_revision(head, source)
        or _siblings_moved(job, read_tip or (lambda repository: None))
    ):
        return None
    return ModelFailedHeadRefusal(
        head=head, failed_job=job.correlation_id, verdict_class=found
    )


class FailedHeadGate:
    """The rule's place in the agent's two idle build paths and the overdue build.

    Holds only the host, the ledger writer and the heads already logged; the need comes
    from the job records, so a restart of the agent loses nothing it needs.
    """

    def __init__(
        self,
        host: ProtocolPostFailureHost,
        record: Callable[[ModelFailedHeadRefusal, datetime], object],
    ) -> None:
        self._host = host
        self._record = record
        self._logged: set[str] = set()

    def follow(self, cmd: ProtocolCommand) -> ProtocolCommand:
        """The build a dev merge asks for: on a pinned dev lane, the integration lane's (OMN-27238).

        The dev lane of an agent that holds the integration lane runs only a promoted
        build, so the converge a newer dev head asks for rebuilds the integration lane.
        """
        if cmd.requested_by not in FOLLOW_REQUESTERS or not dev_lane_is_pinned(
            self._host._allowed_lanes
        ):
            return cmd
        from deploy_agent.events import EnumRuntimeLane  # the agent's own lane enum

        return cmd.model_copy(update={"runtime_lane": EnumRuntimeLane.STABILITY_TEST})

    def refuses(self, cmd: ProtocolCommand) -> bool:
        """Whether the build ``cmd`` is refused; writes the head's one ledger row."""
        if cmd.requested_by not in GATED_REQUESTERS:
            return False
        host = self._host
        if (
            cmd.requested_by in FOLLOW_REQUESTERS
            and dev_lane_is_pinned(host._allowed_lanes)
            and cmd.model_dump(mode="json")["runtime_lane"] == DEV_LANE
        ):
            return (
                True  # OMN-27238: the dev lane is pinned; a dev merge never rebuilds it
            )
        head = host._idle_read_head_ref(INFRA_REPOSITORY)
        if head is None:
            return False
        found = refusal(host.job_store.state_dir, head, host._idle_read_head_ref)
        if found is None:
            return False
        self._record(found, host._idle_converge_now())
        if head not in self._logged:
            self._logged.add(head)
            logger.warning(
                "%s refused: %s %s failed job %s with %s; waits for a newer head "
                "or a signed request friction_type=failed_head_idle_build",
                cmd.requested_by,
                INFRA_REPOSITORY,
                head[:12],
                found.failed_job,
                found.verdict_class.value,
            )
        return True
