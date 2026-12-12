# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The projection handler runs on its own executor, on a real loop (OMN-27210).

On the dev lane the hook event projection fell behind because the handler queued on
the loop's default executor behind model-endpoint calls parked on unreachable
backends. This drives ``run_projection_blocking`` on a real event loop with the
default executor saturated and asserts the projection invocation still completes,
on a projection worker thread, with the caller's context.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator
from contextvars import ContextVar

import pytest

from omnibase_infra.handlers.projection_database_ownership import (
    run_projection_blocking,
)

pytestmark = pytest.mark.integration

#: More blocked workers than the default executor has (min(32, cpus + 4)).
_BLOCKED_MODEL_CALLS = 64

_caller_marker: ContextVar[str] = ContextVar("omn27210_caller_marker", default="")


@contextlib.asynccontextmanager
async def _gate() -> AsyncIterator[None]:
    yield


@pytest.mark.asyncio
async def test_projection_completes_while_default_executor_is_saturated() -> None:
    release = threading.Event()
    blocked = [
        asyncio.create_task(asyncio.to_thread(release.wait))
        for _ in range(_BLOCKED_MODEL_CALLS)
    ]
    try:
        await asyncio.sleep(0.2)
        result = await asyncio.wait_for(
            run_projection_blocking(object(), _gate(), lambda: 7), timeout=5
        )
    finally:
        release.set()
        await asyncio.gather(*blocked)
    assert result == 7


@pytest.mark.asyncio
async def test_projection_runs_on_a_projection_worker_thread() -> None:
    name = await run_projection_blocking(
        object(), _gate(), lambda: threading.current_thread().name
    )
    assert name.startswith("projection_handler")


@pytest.mark.asyncio
async def test_callers_context_reaches_the_worker() -> None:
    _caller_marker.set("carried")
    seen = await run_projection_blocking(object(), _gate(), _caller_marker.get)
    assert seen == "carried"
