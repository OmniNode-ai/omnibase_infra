# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A flooding projection handler leaves the shared gate to its neighbours (OMN-27212).

Drives ``run_projection_blocking`` on a real event loop and the real projection
executor: one handler floods the shared gate with blocking calls while a second
handler's call must still complete promptly, on a projection worker thread.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from omnibase_infra.handlers.projection_database_ownership import (
    PROJECTION_HANDLER_SHARE,
    run_projection_blocking,
)

pytestmark = pytest.mark.integration

_GATE_SLOTS = 8
_HOLD_SECONDS = 0.05


class _Handler:
    """A handler that owns no adapter."""


@pytest.mark.asyncio
async def test_second_handler_completes_while_first_floods_the_gate() -> None:
    gate = asyncio.Semaphore(_GATE_SLOTS)
    lock = threading.Lock()
    state = {"inside": 0, "peak": 0}
    threads: list[str] = []

    def _flood() -> None:
        with lock:
            state["inside"] += 1
            state["peak"] = max(state["peak"], state["inside"])
        time.sleep(_HOLD_SECONDS)
        with lock:
            state["inside"] -= 1

    def _other() -> None:
        threads.append(threading.current_thread().name)

    flooder = _Handler()
    flood = [
        asyncio.create_task(run_projection_blocking(flooder, gate, _flood))
        for _ in range(_GATE_SLOTS * 6)
    ]
    await asyncio.sleep(_HOLD_SECONDS / 2)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await run_projection_blocking(_Handler(), gate, _other)
    waited = loop.time() - started
    await asyncio.gather(*flood)

    assert state["peak"] <= PROJECTION_HANDLER_SHARE
    assert waited < _HOLD_SECONDS * 2.5
    assert threads[0].startswith("projection_handler")
