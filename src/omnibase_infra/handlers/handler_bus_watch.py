# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Keep a lost broker from leaving a runtime cut off for good (OMN-18925).

``HandlerBusWatch`` is the pure decision. The runtime kernel builds
``WatchedEventBus``, which applies it on every supervisor tick and in
its health reading, so ``/health`` (liveness) fails when a restart is the way out.
"""

from __future__ import annotations

import asyncio
import logging

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.handlers.event_bus_recovering import EventBusRecovering
from omnibase_infra.models.model_event_bus_recovery_config import (
    ModelEventBusRecoveryConfig,
)
from omnibase_infra.models.model_event_bus_recovery_state import (
    ModelEventBusRecoveryState,
)
from omnibase_infra.models.model_event_bus_recovery_verdict import (
    ModelEventBusRecoveryVerdict,
)

logger = logging.getLogger(__name__)


class HandlerBusWatch:
    """Decide from one reading of the bus what an outage needs."""

    @property
    def handler_type(self) -> EnumHandlerType:
        """An infrastructure handler."""
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """Effect: this module also holds the bus that reconnects or exits."""
        return EnumHandlerTypeCategory.EFFECT

    def handle(
        self, request: ModelEventBusRecoveryState
    ) -> ModelEventBusRecoveryVerdict:
        """Exit past the bound, else start a worker when none is running."""
        if request.closed or not (request.broker_lost or request.fallback_active):
            return ModelEventBusRecoveryVerdict()
        if request.broker_lost and request.lost_seconds >= request.exit_after_seconds:
            return ModelEventBusRecoveryVerdict(
                outage=True, exit_process=True, stalled=True
            )
        return ModelEventBusRecoveryVerdict(
            outage=True,
            start_worker=not request.worker_running,
            stalled=not request.worker_running,
        )


class WatchedEventBus(EventBusRecovering, HandlerBusWatch):
    """The recovering bus, watched: it reconnects or the process ends."""

    _lost_since: float = 0.0

    async def _enter_fallback(self, error: Exception) -> None:
        if not (self._broker_lost or self._fallback_active):
            self._lost_since = self._clock()
        await super()._enter_fallback(error)

    def _exit_after_seconds(self) -> float:
        """The declared bound; a recovery overlay without one takes the shipped."""
        bound = self._recovery_policy.lost_broker_exit_after_seconds
        if bound is None:
            bound = ModelEventBusRecoveryConfig.from_contract().lost_broker_exit_after_seconds
        assert bound is not None, "the shipped recovery contract declares the bound"
        return bound

    def recovery_verdict(self) -> ModelEventBusRecoveryVerdict:
        """Synchronous and lock-free, so a hung recovery step cannot stop it."""
        task = self._recovery_task
        return self.handle(
            ModelEventBusRecoveryState(
                closed=self._recovery_closed,
                broker_lost=self._broker_lost,
                fallback_active=self._fallback_active,
                lost_seconds=self._clock() - self._lost_since,
                exit_after_seconds=self._exit_after_seconds(),
                worker_running=task is not None and not task.done(),
            )
        )

    def _watch_recovery(self) -> bool:
        """Act on the verdict; True while the bus is in an outage."""
        verdict = self.recovery_verdict()
        if verdict.exit_process:
            logger.critical(
                "Runtime event bus has not recovered Kafka for %.0fs; exiting "
                "non-zero so the container restart policy heals the runtime",
                self._exit_after_seconds(),
            )
            self._exit_process(1)
        elif verdict.start_worker:
            logger.critical("Runtime event bus had no recovery worker; starting one")
            self._recovery_task = asyncio.create_task(
                self._recover(), name="runtime-event-bus-recovery"
            )
            self._recovery_task.add_done_callback(self._log_recovery_task_end)
        return verdict.outage

    async def _check_assignments(self) -> None:
        """The supervisor tick: an outage comes before the assignment check."""
        if not self._watch_recovery():
            await super()._check_assignments()

    async def health_check(self) -> dict[str, object]:
        """Unhealthy once the outage is stalled; healthy while it is retried."""
        health = await super().health_check()
        if self.recovery_verdict().stalled:
            return {**health, "healthy": False, "event_bus_recovery_stalled": True}
        return health


__all__: list[str] = ["WatchedEventBus", "HandlerBusWatch"]
