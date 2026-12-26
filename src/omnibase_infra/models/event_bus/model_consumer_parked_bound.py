# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Which parked bound the consume-task watchdog applies to one listener."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from omnibase_infra.models.event_bus.model_consumer_idle_bound_setting import (
    ModelConsumerIdleBoundSetting,
)

if TYPE_CHECKING:
    from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka

__all__ = ["ModelConsumerParkedBound"]

logger = logging.getLogger(__name__)


class ModelConsumerParkedBound(BaseModel):
    """The idle bound of one bus, and which listeners were busy last sweep.

    A listener with a record in dispatch may go a whole serial batch without a
    poll, so it keeps the poll-interval bound. A listener with nothing in
    dispatch has no reason not to poll, so the stored idle bound applies
    (OMN-19355).
    """

    model_config = ConfigDict(extra="forbid")

    setting_read: bool = False
    idle_seconds: float | None = None
    applied: dict[tuple[str, str], float] = Field(default_factory=dict)

    _busy: set[tuple[str, str]] = PrivateAttr(default_factory=set)

    async def load(self) -> None:
        """Read the stored idle bound, once per bus."""
        if self.setting_read:
            return
        self.setting_read = True
        setting = await ModelConsumerIdleBoundSetting.read()
        if setting is None:
            logger.warning(
                "consumer_idle_bound_unread overlay=%s -- every listener keeps "
                "the poll-interval parked bound (OMN-19355)",
                ModelConsumerIdleBoundSetting.overlay_id,
            )
            return
        self.idle_seconds = setting.idle_seconds

    async def watch(self, bus: EventBusKafka) -> None:
        """Sweep the consume tasks every declared interval until shutdown.

        Nothing else reads a consume task back while the bus runs (OMN-17427).
        A sweep that raises is logged and the next one runs; the watchdog
        itself must not be the thing that silently stops.
        """
        interval = bus.config.consume_task_watchdog_interval_seconds
        while not bus._shutdown:
            await asyncio.sleep(interval)
            try:
                await bus._check_consume_tasks()
            except Exception:
                logger.exception("consume_task_watchdog_sweep_failed (OMN-17427)")

    def seconds_for(self, bus: EventBusKafka, key: tuple[str, str]) -> float:
        """The parked bound for the ``(topic, group_id)`` listener, this sweep.

        The sweep after a dispatch ends still gets the long bound: the poll
        clock is as old as the dispatch until the loop has polled again.
        """
        long_bound = bus.config.effective_consume_task_parked_after_seconds
        busy = key in bus._active_serial_batches or key in bus._record_tasks.values()
        was_busy = key in self._busy
        if busy:
            self._busy.add(key)
        else:
            self._busy.discard(key)
        bound = long_bound
        if self.idle_seconds is not None and not busy and not was_busy:
            bound = min(self.idle_seconds, long_bound)
        self.applied[key] = bound
        return bound
