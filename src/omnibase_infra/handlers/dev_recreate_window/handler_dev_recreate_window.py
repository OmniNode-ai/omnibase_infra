# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev runtime recreates at most once a window, on the window's start, announced first (OMN-25912).

On 2026-11-19 the dev runtime was started at 04:33:39Z, 04:54:06Z, 05:12:28Z and 05:38:11Z:
two merge-driven recreates and two ``docker restart`` calls of the same container by the
branch install reapply, each 7 to 14 minutes to ready. This handler is the one decision
every agent-local recreate path asks (the idle converge and the idle restore), extending the
roll window gate's batching rather than adding a second mechanism.

Every value is policy: the window length, its offset, the start grace and the requester
prefixes of a pinned fix come from ``ModelDevRecreatePolicy`` (rendered into
``docker/runtime-policy.env`` from ``contracts/services/runtime_policy.contract.yaml``).
Nothing here names an hour, a length or a requester.

The decision is pure: ``handle(request) -> decision``, no clock, no I/O. ``DevRecreateWindowGate``
holds the one piece of state (the last recreate) and refuses any recreate whose announcement
was not accepted by the bus first.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.enums.enum_dev_recreate_reason import EnumDevRecreateReason
from omnibase_infra.enums.enum_dev_recreate_verdict import EnumDevRecreateVerdict
from omnibase_infra.models.model_dev_recreate_announcement import (
    ModelDevRecreateAnnouncement,
)
from omnibase_infra.models.model_dev_recreate_decision import ModelDevRecreateDecision
from omnibase_infra.models.model_dev_recreate_policy import ModelDevRecreatePolicy
from omnibase_infra.models.model_dev_recreate_request import ModelDevRecreateRequest

logger = logging.getLogger(__name__)

RUNTIME_LANE = "dev"


class RecreateNotAnnouncedError(RuntimeError):
    """A recreate was asked for and its announcement was not accepted by the bus."""


def window_start(policy: ModelDevRecreatePolicy, now: datetime) -> datetime:
    """The start of the window ``now`` falls in: the policy's offset plus whole windows."""
    elapsed = int(now.timestamp()) - policy.offset_seconds
    return datetime.fromtimestamp(
        elapsed // policy.window_seconds * policy.window_seconds
        + policy.offset_seconds,
        tz=UTC,
    )


def probe_release(
    window_start: datetime, blocked: Callable[[datetime], bool], window_seconds: int
) -> datetime | None:
    """The first minute a window a guarded probe covers is free again, or ``None`` (OMN-19998).

    ``blocked(t)`` says whether a guarded probe excludes a recreate at ``t``. A window whose
    start is free needs no release. A covered start is released at the first free minute
    inside the window; with none, the window stays closed. Minute resolution is the agent's
    own check interval.
    """
    if not blocked(window_start):
        return None
    end = window_start + timedelta(seconds=window_seconds)
    at = window_start + timedelta(minutes=1)
    while at < end:
        if not blocked(at):
            return at
        at += timedelta(minutes=1)
    return None


class HandlerDevRecreateWindow:
    """Decide whether the dev runtime may be recreated now (contract-bound, pure)."""

    @property
    def handler_type(self) -> EnumHandlerType:
        """Return the pure compute role."""
        return EnumHandlerType.COMPUTE_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """Return the deterministic compute category."""
        return EnumHandlerTypeCategory.COMPUTE

    def handle(self, request: ModelDevRecreateRequest) -> ModelDevRecreateDecision:
        policy = request.policy
        now = request.now
        if (
            request.target_image_revision
            and request.target_image_revision in request.unhealthy_image_revisions
        ):
            # OMN-27442: the runtime was recreated onto this build and came up unhealthy;
            # recreating onto it again repeats the outage. No requester, pinned or released,
            # passes; a new build (another revision) does.
            return ModelDevRecreateDecision(
                verdict=EnumDevRecreateVerdict.HOLD,
                reason=EnumDevRecreateReason.IMAGE_UNHEALTHY,
                next_recreate_at=window_start(policy, now)
                + timedelta(seconds=policy.window_seconds),
            )
        if request.requested_by.startswith(policy.pinned_fix_requester_prefixes):
            return ModelDevRecreateDecision(
                verdict=EnumDevRecreateVerdict.RECREATE,
                reason=EnumDevRecreateReason.PINNED_FIX,
                next_recreate_at=now,
            )
        if request.requested_by.startswith(policy.released_requester_prefixes):
            # OMN-26703: a build the agent judged overdue skips the hour's start, never the
            # declared gap: the least time between two recreates comes from the policy.
            gap = timedelta(seconds=policy.released_gap_seconds())
            if (
                request.last_recreate_at is not None
                and now - request.last_recreate_at < gap
            ):
                return ModelDevRecreateDecision(
                    verdict=EnumDevRecreateVerdict.HOLD,
                    reason=EnumDevRecreateReason.WINDOW_SPENT,
                    next_recreate_at=request.last_recreate_at + gap,
                )
            return ModelDevRecreateDecision(
                verdict=EnumDevRecreateVerdict.RECREATE,
                reason=EnumDevRecreateReason.RELEASED,
                next_recreate_at=now,
            )
        start = window_start(policy, now)
        following = start + timedelta(seconds=policy.window_seconds)
        if request.last_recreate_at is not None and request.last_recreate_at >= start:
            return ModelDevRecreateDecision(
                verdict=EnumDevRecreateVerdict.HOLD,
                reason=EnumDevRecreateReason.WINDOW_SPENT,
                next_recreate_at=following,
            )
        opens = request.window_opens_at
        if opens is not None and start < opens < following:
            # OMN-19998: a guarded probe covered the start; the grace runs from its end.
            start = opens if now >= opens else start
        if now - start > timedelta(seconds=policy.start_grace_seconds):
            return ModelDevRecreateDecision(
                verdict=EnumDevRecreateVerdict.HOLD,
                reason=EnumDevRecreateReason.WINDOW_MISSED,
                next_recreate_at=following,
            )
        return ModelDevRecreateDecision(
            verdict=EnumDevRecreateVerdict.RECREATE,
            reason=EnumDevRecreateReason.WINDOW_OPEN,
            next_recreate_at=now,
        )


class DevRecreateWindowGate:
    """The agent's stateful gate: window decision, announcement first, then the recreate.

    ``announce`` returns True only when the bus accepted the event. A recreate whose
    announcement was not accepted is refused, so no recreate has no announcement before it.
    A held ask announces the next recreate once per ``next_recreate_at``.
    """

    def __init__(
        self,
        policy: ModelDevRecreatePolicy,
        announce: Callable[[ModelDevRecreateAnnouncement], bool],
        *,
        clock: Callable[[], datetime],
        last_recreate_at: datetime | None = None,
        announced_for: datetime | None = None,
    ) -> None:
        self._clock = clock
        self._policy = policy
        self._announce = announce
        self._handler = HandlerDevRecreateWindow()
        self.last_recreate_at = last_recreate_at
        #: OMN-24562: the stamp an admission replaced, until the job's runtime phase runs.
        self._unspent: tuple[datetime | None] | None = None
        self.window_release: Callable[[datetime], datetime | None] | None = None
        self._last_announced_for: datetime | None = announced_for
        self.last_decision: ModelDevRecreateDecision | None = None
        #: OMN-27442: image revisions the runtime already came up unhealthy on.
        self.unhealthy_image_revisions: tuple[str, ...] = ()

    @property
    def announced_for(self) -> datetime | None:
        """The next recreate time last announced, for a caller that persists it."""
        return self._last_announced_for

    def permit(
        self, requested_by: str, now: datetime, target_image_revision: str = ""
    ) -> bool:
        """Whether ``requested_by`` may recreate the dev runtime at ``now``.

        True means the recreate was announced and is recorded as started; the caller
        must run it. False means hold; the next recreate was announced once. Raises
        ``RecreateNotAnnouncedError`` when a recreate's announcement was not accepted.
        """
        decision = self._handler.handle(
            ModelDevRecreateRequest(
                policy=self._policy,
                now=now,
                requested_by=requested_by,
                last_recreate_at=self.last_recreate_at,
                window_opens_at=(
                    None
                    if self.window_release is None
                    else self.window_release(window_start(self._policy, now))
                ),
                target_image_revision=target_image_revision,
                unhealthy_image_revisions=self.unhealthy_image_revisions,
            )
        )
        self.last_decision = decision
        immediate = decision.verdict is EnumDevRecreateVerdict.RECREATE
        if immediate or decision.next_recreate_at != self._last_announced_for:
            accepted = self._publish(decision, requested_by, now, immediate)
            if immediate and not accepted:
                logger.error(
                    "dev recreate refused: its announcement was not accepted "
                    "friction_type=dev_recreate_not_announced requested_by=%s",
                    requested_by,
                )
                raise RecreateNotAnnouncedError(requested_by)
            if accepted:
                self._last_announced_for = decision.next_recreate_at
        if immediate:
            self._unspent = (self.last_recreate_at,)
            self.last_recreate_at = now
        return immediate

    def unspend(self) -> bool:
        """Give back the window the newest admission took, for a job that never recreated.

        OMN-24562: an admission stamps ``last_recreate_at`` before the job runs. A job the
        rollback guard refuses runs no runtime phase, so it recreated nothing and its
        stamp restarted the released-build hold (1800 s) on every refused ask. True when
        a stamp was given back.
        """
        if self._unspent is None:
            return False
        (self.last_recreate_at,) = self._unspent
        self._unspent = None
        return True

    def allow(
        self,
        requested_by: str,
        observed_last: datetime | None = None,
        target_image_revision: str = "",
    ) -> bool:
        """The agent's idle paths: permit now, a refused announcement reads as hold.

        ``observed_last`` is the newest recreate the job records show, so a recreate this
        gate did not permit (a merge's job) still spends its window.
        """
        if observed_last is not None and (
            self.last_recreate_at is None or observed_last > self.last_recreate_at
        ):
            self.last_recreate_at = observed_last
            self._unspent = None
        try:
            return self.permit(requested_by, self._clock(), target_image_revision)
        except RecreateNotAnnouncedError:
            return False

    def run_recreate(
        self, requested_by: str, now: datetime, recreate: Callable[[], None]
    ) -> bool:
        """Announce, then recreate. Returns False on hold; raises when not announced."""
        if not self.permit(requested_by, now):
            return False
        recreate()
        return True

    def _publish(
        self,
        decision: ModelDevRecreateDecision,
        requested_by: str,
        now: datetime,
        immediate: bool,
    ) -> bool:
        try:
            return bool(
                self._announce(
                    ModelDevRecreateAnnouncement(
                        event_id=uuid4(),
                        runtime_lane=RUNTIME_LANE,
                        requested_by=requested_by,
                        announced_at=now,
                        next_recreate_at=decision.next_recreate_at,
                        reason=decision.reason,
                        immediate=immediate,
                    )
                )
            )
        except Exception:
            logger.exception(
                "dev recreate announcement could not be published "
                "friction_type=dev_event_publish_failed"
            )
            return False
