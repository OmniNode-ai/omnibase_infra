# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy agent's way in to the queued request priority handler (OMN-26718).

The agent runs from its own checkout beside a published ``omnibase_infra`` that does not carry
this handler, so it loads the handler and its models by path (as it does the dev boot guard).
``request`` turns the agent's queued commands into the handler's request.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from omnibase_infra.protocols.protocol_queued_command import (
        ProtocolQueuedCommand,
    )
    from omnibase_infra.protocols.protocol_queued_deploy import ProtocolQueuedDeploy


class _QueuedAtOffset(Protocol):
    offset: int

    @property
    def command(self) -> ProtocolQueuedCommand: ...


class _Supersession(Protocol):
    superseded: _QueuedAtOffset
    superseded_by_sha: str
    superseded_by_correlation_id: str
    reason: str


class _Plan(Protocol):
    superseded: Sequence[_Supersession]


class _JobStore(Protocol):
    def record_superseded(
        self,
        *,
        correlation_id: str,
        command: object,
        superseded_by_sha: str,
        superseded_by_correlation_id: str,
        reason: str,
    ) -> object: ...


class _Consumer(Protocol):
    job_store: _JobStore
    on_superseded: Callable[[_Supersession], object] | None

    def _command_payload(self, message: object) -> object: ...


_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_TAIL_FOLD = "handlers/queued_request_priority/handler_queued_tail_fold.py"
_MODULES = (
    "models/model_queued_request_entry.py",
    "models/model_queued_request_priority_request.py",
    "models/model_queued_request_priority_decision.py",
    "models/model_queued_tail_fold_request.py",
    "models/model_queued_tail_fold_decision.py",
    _TAIL_FOLD,
    "handlers/queued_request_priority/handler_queued_request_priority.py",
)


def _load() -> ModuleType:
    for relative in _MODULES:
        name = "omnibase_infra." + relative.removesuffix(".py").replace("/", ".")
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                name, _PACKAGE_ROOT / relative
            )
            assert spec is not None and spec.loader is not None
            sys.modules[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def handler_class() -> type:
    """The handler class; the caller builds and calls it."""
    handler_cls: type = _load().HandlerQueuedRequestPriority
    return handler_cls


logger = logging.getLogger("deploy_agent.consumer")


def newest_containing(
    queued: Sequence[ProtocolQueuedDeploy],
    index: int,
    limit: int,
    group: Sequence[ProtocolQueuedDeploy],
    known: Callable[[str, str], bool | None],
) -> int | None:
    """Position of the newest command that safely replaces ``queued[index:]``'s run."""
    # OMN-26316. ``queued[index]`` does not contain the group's last member,
    # but the NEWEST command of the foldable run behind it may contain that
    # member and every command between. Two PR heads and the merge carrying
    # both are not ancestor-related pairwise, and the consecutive scan ended
    # at the first, rebuilding each stale ref in turn at a mean service time
    # over 1700 s (queue_depth, 2026-11-24). Every command passed over must
    # pass the static rules, be no redelivered copy and be PROVEN contained in
    # the runner: anything unproven or negative returns None and the group ends
    # where the consecutive scan ended. Only the newest command is a candidate,
    # so a poll asks at most one question per queued command. The head was
    # vetted by the lineage fence, so the runner descends from the running ref.
    run = queued[index:limit]
    if len(run) < 2:
        return None
    runner_ref = run[-1].command.git_ref
    members = [group[-1], *run[:-1]]
    if all(known(m.command.git_ref, runner_ref) is True for m in members):
        return index + len(run) - 1
    return None


def record_supersessions(
    consumer: _Consumer, plan: _Plan, messages_by_offset: dict[int, object]
) -> list[str]:
    """Write each superseded command's terminal record, then announce it.

    Record first, announce second, and never the reverse: the durable
    record is what makes the supersession survive a broker outage or a
    crash, and it carries ``result_publish_pending`` so the agent's own
    retry loop owes the event even if the hook below never fires.
    """
    ids: list[str] = []
    for supersession in plan.superseded:
        superseded_cmd = supersession.superseded.command
        record_msg = messages_by_offset[supersession.superseded.offset]
        consumer.job_store.record_superseded(
            correlation_id=superseded_cmd.correlation_id,
            command=consumer._command_payload(record_msg),
            superseded_by_sha=supersession.superseded_by_sha,
            superseded_by_correlation_id=supersession.superseded_by_correlation_id,
            reason=supersession.reason,
        )
        logger.info(
            "coalesce: %s (ref=%s) superseded by %s (ref=%s)",
            superseded_cmd.correlation_id,
            superseded_cmd.git_ref,
            supersession.superseded_by_correlation_id,
            supersession.superseded_by_sha,
        )
        if consumer.on_superseded is not None:
            try:
                consumer.on_superseded(supersession)
            except Exception:
                logger.exception(
                    "coalesce: publishing the superseded event for %s failed; the "
                    "durable record is written and the publish is still owed",
                    superseded_cmd.correlation_id,
                )
        ids.append(superseded_cmd.correlation_id)
    return ids


def _entry(queued: ProtocolQueuedDeploy) -> object:
    command = queued.command
    return _load().ModelQueuedRequestEntry(
        correlation_id=command.correlation_id,
        runtime_lane=command.runtime_lane.value,
        requested_by=command.requested_by,
        git_ref=command.git_ref,
        scope=command.scope.value,
        build_source=command.build_source.value,
        services=tuple(command.services),
        rollback_declared=command.rollback is not None,
        pinned_image=bool(command.image_ref or command.image_digest),
        requested_at=command.requested_at,
    )


def carried_tail(
    supersession: Callable[..., object],
    runner: ProtocolQueuedDeploy,
    tail: Sequence[ProtocolQueuedDeploy],
    contains: Callable[[str, str], bool | None],
    now: datetime,
) -> list[object]:
    """The queued commands behind ``runner`` that the build it starts at ``now`` carries.

    ``supersession`` builds one record (queued command, the runner's sha and correlation id, why).
    The scan is a prefix and stops at the first command not carried, so order is kept and the
    ancestry question is asked once per command at most (OMN-26369).
    """
    module = _load()
    fold = sys.modules[
        "omnibase_infra." + _TAIL_FOLD.removesuffix(".py").replace("/", ".")
    ]
    handler = fold.HandlerQueuedTailFold()
    prioritiser = module.HandlerQueuedRequestPriority()
    head = _entry(runner)
    folded: list[object] = []
    for queued in tail:
        candidate = _entry(queued)
        same = module.ModelQueuedRequestPriorityRequest(
            entries=(head, candidate), supersede_queue=False
        )
        decision = handler.handle(
            fold.ModelQueuedTailFoldRequest(
                runner=head,
                candidate=candidate,
                same_work=prioritiser.handle(same).foldable == 2,
                contained_in_runner=contains(
                    queued.command.git_ref, runner.command.git_ref
                ),
                now=now,
            )
        )
        if not decision.carried:
            break
        folded.append(
            supersession(
                superseded=queued,
                superseded_by_sha=runner.command.git_ref,
                superseded_by_correlation_id=runner.command.correlation_id,
                reason=f"superseded by {runner.command.correlation_id} at "
                f"{runner.command.git_ref}, which starts now and already carries it: "
                f"{decision.reason}",
            )
        )
    return folded


def announce_queued_behind(
    hook: Callable[[object, int, datetime | None], None],
    remaining: Sequence[ProtocolQueuedDeploy],
    now: datetime,
    mean_service_seconds: float | None,
) -> None:
    """Tell ``hook`` of each command that stays queued: its place and its earliest start.

    The place counts the commands that run before it, the accepted one included; the start is
    ``now`` plus that many mean service times, ``None`` while no job has completed. A hook
    failure is logged and never stops the poll (OMN-26369).
    """
    try:
        for place, queued in enumerate(remaining, start=1):
            start = (
                now + timedelta(seconds=mean_service_seconds * place)
                if mean_service_seconds
                else None
            )
            hook(queued.command, place, start)
    except Exception:
        logging.getLogger(__name__).exception("queued-behind announcement failed")


def request(
    queued: Sequence[ProtocolQueuedDeploy],
    *,
    supersede_queue: bool,
    now: datetime | None = None,
) -> object:
    """The handler's request for ``queued`` commands, head first (``now``: see the age cap)."""
    return _load().ModelQueuedRequestPriorityRequest(
        entries=tuple(_entry(q) for q in queued),
        supersede_queue=supersede_queue,
        now=now,
    )
