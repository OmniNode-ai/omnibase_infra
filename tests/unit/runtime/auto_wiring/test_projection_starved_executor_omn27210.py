# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A projection handler is never queued behind unrelated blocking work (OMN-27210).

Read off the dev lane on 2026-12-12: the runtime member projected hook events at
about 10 a minute while about 70 a minute arrived, although the projection
handler itself takes 0.011 ms an event. The member's model-endpoint calls were
parked on unreachable backends, each holding a worker of the loop's DEFAULT
executor, and the projection callback dispatched ``handle`` with
``asyncio.to_thread`` onto that same executor. Every event therefore waited for a
worker some model call was holding, and the serial consume loop paid that wait
once per record.

A projection invocation runs on its own bounded executor, sized to
``PROJECTION_HANDLER_MAX_INFLIGHT``, so the wait on a model backend is never a
wait on the projection.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    _make_projection_dispatch_callback,
)
from tests.helpers.application_db_topology import (
    configure_projection_dsns,
    projection_database_target,
)

_PATCH_BUILD_ADAPTER = (
    "omnibase_infra.runtime.auto_wiring.handler_wiring._build_projection_db_adapter"
)
_PATCH_ENVIRON_GET = "omnibase_infra.runtime.auto_wiring.handler_wiring.os.environ.get"

DB_TARGET = projection_database_target("delegation_events")
SUBSCRIBE_TOPICS = ("onex.evt.platform.node-heartbeat.v1",)

#: The recorded batch size, and the arrival rate it must keep up with (70 a
#: minute on the lane). A batch this size finishing inside the bound below runs
#: at hundreds of events a second, far above any arrival rate.
BATCH = 500
BATCH_BOUND_SECONDS = 10.0

#: More blocked workers than the default executor has (min(32, cpus + 4)).
BLOCKED_MODEL_CALLS = 64


class _InstantHandler:
    """The hook-event projection handler: no I/O, microseconds an event."""

    def __init__(self) -> None:
        self.entered = 0

    def handle(self, input_data: dict[str, Any]) -> dict[str, Any]:
        self.entered += 1
        return {"rows_upserted": 1}


def _envelope() -> MagicMock:
    envelope = MagicMock()
    envelope.topic = SUBSCRIBE_TOPICS[0]
    envelope.payload = {"flow_window": {"node_id": str(uuid.uuid4())}}
    envelope.correlation_id = uuid.uuid4()
    return envelope


@pytest.fixture(autouse=True)
def _configured_projection_dsn(monkeypatch: pytest.MonkeyPatch) -> None:
    configure_projection_dsns(monkeypatch)


async def _starve_default_executor(release: threading.Event) -> list[Any]:
    """Park a worker per blocked model call, as unreachable backends do."""
    loop = asyncio.get_running_loop()
    parked = [
        loop.run_in_executor(None, release.wait) for _ in range(BLOCKED_MODEL_CALLS)
    ]
    await asyncio.sleep(0.1)
    return parked


async def _serial_batch(callback: Any) -> float:
    """Await one callback at a time, the way the serial consume loop does."""
    started = time.monotonic()
    for _ in range(BATCH):
        await callback(_envelope())
    return time.monotonic() - started


async def _drive(*, starve: bool) -> tuple[_InstantHandler, float | None]:
    handler = _InstantHandler()
    callback = _make_projection_dispatch_callback(handler, DB_TARGET, SUBSCRIBE_TOPICS)
    release = threading.Event()
    parked: list[Any] = []
    elapsed: float | None = None
    try:
        if starve:
            parked = await _starve_default_executor(release)
        with (
            patch(_PATCH_ENVIRON_GET, return_value="postgresql://fixture"),
            patch(_PATCH_BUILD_ADAPTER, return_value=MagicMock()),
        ):
            try:
                elapsed = await asyncio.wait_for(
                    _serial_batch(callback), timeout=BATCH_BOUND_SECONDS
                )
            except TimeoutError:
                elapsed = None
    finally:
        release.set()
        if parked:
            await asyncio.gather(*parked)
    return handler, elapsed


@pytest.mark.unit
def test_batch_completes_while_model_calls_hold_the_default_executor() -> None:
    handler, elapsed = asyncio.run(_drive(starve=True))

    assert elapsed is not None, (
        f"{handler.entered} of {BATCH} events were projected in "
        f"{BATCH_BOUND_SECONDS:.0f}s while {BLOCKED_MODEL_CALLS} blocked model "
        "calls held the default executor: the projection handler queued behind them"
    )
    assert handler.entered == BATCH


@pytest.mark.unit
def test_batch_completes_with_a_free_default_executor() -> None:
    """Positive control: the same batch, nothing blocked, is fast.

    Without it the test above could only be proving the harness is slow.
    """
    handler, elapsed = asyncio.run(_drive(starve=False))

    assert elapsed is not None
    assert handler.entered == BATCH


class _StarvedHandlers:
    """A handler queued behind a starved default executor, as the member's was."""

    def __init__(self, starved: set[int]) -> None:
        self.starved = starved
        self.cancelled: list[int] = []
        self.handled: list[int] = []

    async def __call__(self, offset: int) -> None:
        if offset in self.starved:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled.append(offset)
                raise
        self.handled.append(offset)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_dispatch_past_its_deadline_is_cancelled_and_the_loop_keeps_polling() -> (
    None
):
    """A dispatch stuck behind blocked work is cancelled; the consume task polls on."""
    from tests.unit.event_bus.test_omn19355_dispatch_deadline import (
        HUNG,
        _config,
        _Harness,
        _PartitionLog,
    )

    handlers = _StarvedHandlers({HUNG})
    log = _PartitionLog([HUNG, HUNG + 1, HUNG + 2])
    harness = _Harness(_config(), log, handlers)
    try:
        await harness.run()
        assert handlers.cancelled == [HUNG], (
            "the dispatch past its deadline was abandoned"
        )
        assert handlers.handled == [HUNG + 1, HUNG + 2], (
            "the consume loop stopped polling after the deadline"
        )
        assert log.max_poll_gap() < 5.0, "the consume task went quiet past the deadline"
    finally:
        await harness.close()


@pytest.mark.unit
def test_the_projection_pool_is_the_size_of_the_inflight_gate() -> None:
    from omnibase_infra.handlers.projection_database_ownership import (
        _PROJECTION_EXECUTOR,
    )
    from omnibase_infra.runtime.auto_wiring.handler_wiring import (
        PROJECTION_HANDLER_MAX_INFLIGHT,
    )

    assert _PROJECTION_EXECUTOR._max_workers == PROJECTION_HANDLER_MAX_INFLIGHT
