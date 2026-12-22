# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""HandlerStuckRelease: is a slot's unfinished release due for its one alarm?

Pure: the reaper reads the lease and runs the teardown, this decides.

Ticket: OMN-18896
"""

from __future__ import annotations

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.handlers.prepr_teardown_slot.stuck_release import (
    Episode,
    due,
    follow,
)
from omnibase_infra.models.prepr_slot.model_slot_release_episode import (
    ModelSlotReleaseEpisode,
)
from omnibase_infra.models.prepr_slot.model_stuck_release_request import (
    ModelStuckReleaseRequest,
)
from omnibase_infra.models.prepr_slot.model_stuck_release_result import (
    ModelStuckReleaseResult,
)


class HandlerStuckRelease:
    """Follow one slot's release across reaper ticks."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.COMPUTE_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.COMPUTE

    def handle(self, request: ModelStuckReleaseRequest) -> ModelStuckReleaseResult:
        """Return the episode to keep and whether its alarm is due."""
        episode = follow(
            Episode(**request.episode.model_dump(mode="json"))
            if request.episode
            else None,
            verdict=request.verdict,
            holder=request.holder,
            now=request.now,
        )
        if episode is None:
            return ModelStuckReleaseResult(episode=None, alarm_due=False)
        return ModelStuckReleaseResult(
            episode=ModelSlotReleaseEpisode(**episode._asdict()),
            alarm_due=due(episode, now=request.now),
        )


__all__: list[str] = ["HandlerStuckRelease"]
