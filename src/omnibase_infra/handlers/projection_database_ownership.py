# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Admit one message at a time to a projection handler that owns its adapter (OMN-26430).

A runner-shaped projection handler builds its database adapter in ``__init__`` and
connects, uses and closes it inside one ``asyncio.run`` per message. The adapter
lives on the INSTANCE, so two threads inside ``handle`` together are one adapter
connected, used and closed on two loops at once. On the dev lane on 2026-11-23 that
state ended the runtime process twice with a segfault in the asyncpg protocol
extension and no log line, and the deploy agent rolled the lane back both times.

The runtime dispatches a projection handler with ``asyncio.to_thread`` and admits up
to ``PROJECTION_HANDLER_MAX_INFLIGHT`` threads. This module is the per-handler lock
in front of that gate: an adapter owner is admitted one message at a time, and a
handler that is handed its adapter per call (it shares nothing between threads) is
admitted as before.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import partial
from typing import Final
from weakref import WeakKeyDictionary

# OMN-27210. The projection handler runs on an executor of its own. On the loop's
# default executor it queued behind every other ``to_thread`` in the process, and on
# 2026-12-12 those were model-endpoint calls parked on unreachable backends: each hook
# event waited for a worker one of them held (about 10 events a minute projected
# against about 70 arriving, for a handler that takes 0.011 ms). The pool is the size
# of the runtime's inflight gate (``PROJECTION_HANDLER_MAX_INFLIGHT``), so the gate
# never admits a call the pool cannot start.
_PROJECTION_EXECUTOR: Final[ThreadPoolExecutor] = ThreadPoolExecutor(
    max_workers=8, thread_name_prefix="projection_handler"
)

#: Most of the shared inflight gate one handler may hold at once (OMN-27212). On the
#: dev lane on 2026-12-14 one handler (the savings writer, each call parked in a
#: runtime delivery for seconds) held six of the eight slots in eight of eight py-spy
#: dumps and the hook-event writer held none: 42 seconds a dispatch against 5 to 10 for
#: the other projections, 0.3 records a second drained against 4 arriving. Half the
#: gate leaves the other half to every other handler.
PROJECTION_HANDLER_SHARE: Final[int] = 4

# Held strongly beside its locks: a handler lives as long as the runtime, and the
# strong reference keeps ``id`` from naming a different handler after a collection.
_OWNER_LOCKS: dict[
    int, tuple[object, WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]]
] = {}
_HANDLER_SHARES: dict[
    int,
    tuple[object, WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]],
] = {}


def serves_its_own_database(handler_instance: object) -> bool:
    """Whether the handler carries a DB adapter it opened itself.

    A handler on the DB-injection arm receives its adapter from the runtime as
    ``input_data["_db"]`` and holds none of its own. A runner-shaped handler
    constructs an async pool adapter in ``__init__`` and reaches it through
    ``self.db`` -- the runtime never sees that adapter's construction and cannot
    scope its lifetime.
    """
    if getattr(handler_instance, "onex_projection_single_loop_database", False):
        # The handler declares every statement runs on the one loop of its own pool
        # host, so concurrent messages share nothing across loops (OMN-27212). The
        # hook-event writer batches the messages in flight (OMN-27498); admitted one
        # at a time, every batch was a batch of one.
        return False
    db = getattr(handler_instance, "db", None)
    if db is None:
        return False
    return callable(getattr(db, "connect", None)) and callable(
        getattr(db, "close", None)
    )


@contextlib.asynccontextmanager
async def owned_database_gate(handler_instance: object) -> AsyncIterator[None]:
    """Hold the handler's lock for the call when it owns its adapter; else pass."""
    if not serves_its_own_database(handler_instance):
        yield
        return
    _, by_loop = _OWNER_LOCKS.setdefault(
        id(handler_instance), (handler_instance, WeakKeyDictionary())
    )
    loop = asyncio.get_running_loop()
    lock = by_loop.get(loop)
    if lock is None:
        lock = by_loop[loop] = asyncio.Lock()
    async with lock:
        yield


@contextlib.asynccontextmanager
async def handler_share_gate(handler_instance: object) -> AsyncIterator[None]:
    """Admit at most ``PROJECTION_HANDLER_SHARE`` calls of one handler at a time."""
    _, by_loop = _HANDLER_SHARES.setdefault(
        id(handler_instance), (handler_instance, WeakKeyDictionary())
    )
    loop = asyncio.get_running_loop()
    share = by_loop.get(loop)
    if share is None:
        share = by_loop[loop] = asyncio.Semaphore(PROJECTION_HANDLER_SHARE)
    async with share:
        yield


async def run_projection_blocking[T](
    handler_instance: object,
    inflight_gate: contextlib.AbstractAsyncContextManager[object],
    invoke: Callable[[], T],
) -> T:
    """Run one blocking projection invocation on the projection executor.

    The adapter owner's lock and the handler's share of the gate are taken ahead of
    the shared inflight gate so their waits hold no inflight slot (OMN-26430,
    OMN-27212); the caller's context is carried onto the
    worker thread as ``asyncio.to_thread`` would have done.
    """
    async with (
        owned_database_gate(handler_instance),
        handler_share_gate(handler_instance),
        inflight_gate,
    ):
        return await asyncio.get_running_loop().run_in_executor(
            _PROJECTION_EXECUTOR, partial(copy_context().run, invoke)
        )
