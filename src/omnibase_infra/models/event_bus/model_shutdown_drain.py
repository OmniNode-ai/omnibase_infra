# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One Kafka bus's stop: what it waits for, what it holds, and what it cuts."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, PrivateAttr

from omnibase_infra.models.event_bus.model_live_dispatch_settler import (
    ModelLiveDispatchSettler,
)
from omnibase_infra.models.event_bus.model_shutdown_drain_setting import (
    ModelShutdownDrainSetting,
)

if TYPE_CHECKING:
    from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
    from omnibase_infra.event_bus.models import ModelEventMessage
    from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig

__all__ = ["ModelShutdownDrain"]

logger = logging.getLogger(__name__)


class ModelShutdownDrain(BaseModel):
    """The stop state of one bus (OMN-27109)."""

    model_config = ConfigDict(extra="forbid")

    setting_read: bool = False
    draining: bool = False
    closed: bool = False

    _task: asyncio.Task[None] | None = PrivateAttr(default=None)
    _correlations: dict[asyncio.Future[None], str] = PrivateAttr(default_factory=dict)

    async def load(self, config: ModelKafkaEventBusConfig) -> ModelKafkaEventBusConfig:
        """``config`` with the stored drain bound, read once per bus."""
        if self.setting_read:
            return config
        self.setting_read = True
        setting = await ModelShutdownDrainSetting.read()
        if setting is None:
            return config
        return config.model_copy(
            update={"consumer_shutdown_drain_seconds": setting.drain_seconds}
        )

    def reset(self) -> None:
        """The bus has started again."""
        self.draining = False
        self.closed = False
        self._task = None

    def track(
        self,
        dispatch: asyncio.Future[None],
        event_message: ModelEventMessage | None,
    ) -> None:
        """Remember which run a live dispatch belongs to."""
        if event_message is None:
            return
        self._correlations[dispatch] = str(event_message.headers.correlation_id)
        dispatch.add_done_callback(lambda done: self._correlations.pop(done, None))

    def hold_new_work(
        self, bus: EventBusKafka, topic: str, group_id: str, msg: object
    ) -> None:
        """While a stop waits, pause a group at a record of no run in flight."""
        if not self.draining:
            return
        headers = dict(getattr(msg, "headers", None) or ())
        correlation_id = headers.get("correlation_id", b"").decode(errors="replace")
        if correlation_id in set(self._correlations.values()):
            return
        bus._paused_subscriptions.update(
            sid for gid, sid, _ in bus._subscribers.get(topic, []) if gid == group_id
        )
        bus._pause_group_consumer(topic, group_id)

    async def drain(self, bus: EventBusKafka) -> None:
        """Wait for the runs in flight, then cut what is left.

        A runtime calls this before it stops, and ``close`` calls it too; every
        caller waits on the one drain. While it waits, a record of no run in
        flight is left uncommitted for the next consumer; the later records of a
        run in flight are still taken, because a run that is several hops on the
        bus could not finish otherwise. At the bound the dispatches still running
        are cancelled with the producer open, so a handler publishes its typed
        shutdown record.
        """
        if self._task is None:
            self._task = asyncio.create_task(self._drain_then_cut(bus))
        await asyncio.shield(self._task)

    async def claim_close(self, bus: EventBusKafka) -> bool:
        """Drain, then say whether this caller is the one that closes."""
        await self.drain(bus)
        first, self.closed = not self.closed, True
        return first

    async def _drain_then_cut(self, bus: EventBusKafka) -> None:
        self.draining = True
        # OMN-19260: a stop is not a death, even if it ends in a kill.
        for delivery in list(bus._marked_deliveries):
            await delivery.restore()
        await self._wait_for_runs_in_flight(bus)
        async with bus._lock:
            bus._shutdown = True

        # OMN-19260: a dispatch the stop has to cancel is counted as a stop,
        # including a later hop marked while the drain waited.
        for delivery in list(bus._marked_deliveries):
            await delivery.restore()

        # OMN-21229: pause every subscription, then settle what is running. The
        # consume loops leave on ``_shutdown`` by themselves.
        for sub_topic, sub_group in list(bus._group_consumers):
            bus._paused_subscriptions.update(
                sid
                for gid, sid, _ in bus._subscribers.get(sub_topic, [])
                if gid == sub_group
            )
        # OMN-20117: publishing stays open while these are cancelled.
        await ModelLiveDispatchSettler(
            drain_seconds=0.0,
            grace_seconds=bus.config.consumer_shutdown_cancel_grace_seconds,
        ).settle(bus._live_dispatches, bus._record_tasks)

    async def _wait_for_runs_in_flight(self, bus: EventBusKafka) -> None:
        """Wait up to the drain bound for every dispatch, including later hops."""
        loop = asyncio.get_running_loop()
        bound = bus.config.consumer_shutdown_drain_seconds
        deadline = loop.time() + bound
        while live := [d for d in bus._live_dispatches if not d.done()]:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return
            logger.info(
                "shutdown_drain_waiting live_dispatches=%d remaining_seconds=%.1f "
                "drain_seconds=%.1f (OMN-27109)",
                len(live),
                remaining,
                bound,
            )
            await asyncio.wait(
                live, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
            )
