# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Leave the consumer groups once a runtime's abandoned dispatches reach the limit (OMN-27109)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable

from pydantic import BaseModel, ConfigDict, PrivateAttr

__all__ = ["ModelOrphanGroupDeparture"]

logger = logging.getLogger(__name__)


class ModelOrphanGroupDeparture(BaseModel):
    """The one departure a bus starts, kept so a second orphan does not start another."""

    model_config = ConfigDict(extra="forbid")

    _task: asyncio.Task[None] | None = PrivateAttr(default=None)

    def start(
        self,
        consumers: Iterable[tuple[str, str]],
        stop_topic: Callable[[str], Awaitable[None]],
        orphaned: int,
        limit: int,
    ) -> None:
        """Stop every consumer, once ``orphaned`` reaches ``limit``, in a task of its own.

        The consume loop that met the limit cannot stop itself: stopping a
        topic cancels that loop's task. A member that keeps its partitions
        while it cannot dispatch starves the healthy member of its group, as
        h051 starved h201 on 2026-12-10, so it stops them and the group
        rebalances.
        """
        if orphaned < limit or (self._task is not None and not self._task.done()):
            return
        logger.error(
            "orphan_limit_reached orphaned=%s limit=%s -- stopping every "
            "consumer so the consumer groups rebalance to a healthy member "
            "(OMN-27109)",
            orphaned,
            limit,
        )
        self._task = asyncio.create_task(
            self._stop_all(tuple({key[0] for key in consumers}), stop_topic)
        )

    @staticmethod
    async def _stop_all(
        topics: tuple[str, ...], stop_topic: Callable[[str], Awaitable[None]]
    ) -> None:
        for topic in topics:
            await stop_topic(topic)
