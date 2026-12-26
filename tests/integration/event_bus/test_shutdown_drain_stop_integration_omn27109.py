# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27109: a real bus stopped the way the runtime kernel stops it.

The kernel sends the stop as ``await event_bus.drain_for_stop()`` and then
``await event_bus.close()`` (``service_kernel.py``, OMN-27109 seam). Here a
real ``EventBusKafka`` -- fake producer, fake consumers, no broker -- takes
three commands through that stop: a run that finishes inside the stored bound
publishes its terminal, a run still going at the bound answers its
cancellation with a typed shutdown record, and a command that lands while the
stop waits is neither started nor committed.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import AsyncMock, patch
from uuid import UUID, uuid4

import pytest
from pydantic import BaseModel, ConfigDict

from tests.unit.event_bus.test_shutdown_drain_reads_settings_omn27109 import (
    _bus_with_stored_bound,
    _Consumer,
    _msg,
    _subscribe,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

RUN_TOPIC = "omn27109-stop-run"
TERMINAL_TOPIC = "omn27109-stop-terminal"
SHUTDOWN_RECORD_TOPIC = "omn27109-stop-shutdown-record"


class ModelRunTerminal(BaseModel):
    """What a run publishes when it finished inside the bound."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    correlation_id: UUID
    status: Literal["completed"]


class ModelShutdownRecord(BaseModel):
    """What a run cut at the bound publishes as it answers its cancellation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    correlation_id: UUID
    failure_class: Literal["runtime_shutdown"]


def _producer(sent: list[tuple[str, bytes]]) -> AsyncMock:
    """A producer that records each publish, its value included."""
    producer = AsyncMock()
    producer._closed = False

    async def _send(topic: str, **kwargs: Any) -> asyncio.Future[Any]:
        sent.append((topic, bytes(kwargs.get("value") or b"")))
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        future.set_result(SimpleNamespace(topic=topic, partition=0, offset=1))
        return future

    producer.send = AsyncMock(side_effect=_send)
    return producer


@pytest.mark.asyncio
async def test_stop_finishes_one_run_cuts_another_and_holds_the_new_command() -> None:
    """Run A ends inside the bound, run B records the cut, the new waits."""
    sent: list[tuple[str, bytes]] = []
    run_a, run_b, new_command = uuid4(), uuid4(), uuid4()
    started: list[UUID] = []
    release_a = asyncio.Event()
    runs = _Consumer(RUN_TOPIC)

    async def _run_a(_message: Any) -> None:
        started.append(run_a)
        await release_a.wait()
        terminal = ModelRunTerminal(correlation_id=run_a, status="completed")
        await bus.publish(TERMINAL_TOPIC, None, terminal.model_dump_json().encode())

    async def _run_b(_message: Any) -> None:
        started.append(run_b)
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            record = ModelShutdownRecord(
                correlation_id=run_b, failure_class="runtime_shutdown"
            )
            await bus.publish(
                SHUTDOWN_RECORD_TOPIC, None, record.model_dump_json().encode()
            )

    async def _run_new(_message: Any) -> None:
        started.append(new_command)

    async def _on_command(message: Any) -> None:
        handlers = {run_a: _run_a, run_b: _run_b, new_command: _run_new}
        await handlers[message.headers.correlation_id](message)

    with patch(
        "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
        return_value=_producer(sent),
    ):
        bus = await _bus_with_stored_bound(0.5)
        _subscribe(bus, runs, _on_command)
        runs.queue.extend([_msg(RUN_TOPIC, 10, run_a), _msg(RUN_TOPIC, 11, run_b)])
        await asyncio.sleep(0.15)
        assert started == [run_a, run_b], "both runs must start before the stop"
        assert sent == [], "both runs must still be in flight when the stop arrives"
        loop = asyncio.get_running_loop()
        stopped_at = loop.time()
        stop = asyncio.create_task(bus.drain_for_stop())
        await asyncio.sleep(0.1)
        runs.queue.append(_msg(RUN_TOPIC, 12, new_command))
        release_a.set()
        await asyncio.wait_for(stop, timeout=5.0)
        waited = loop.time() - stopped_at
        await bus.close()

    assert 0.45 <= waited < 3.0, "the stop waited out the stored bound"
    assert started == [run_a, run_b], "the new command must not be started"
    assert max(runs.commits) == 12, "the new command must stay uncommitted"
    [terminal] = [
        ModelRunTerminal.model_validate_json(value)
        for topic, value in sent
        if topic == TERMINAL_TOPIC
    ]
    assert terminal.correlation_id == run_a
    assert terminal.status == "completed"
    [shutdown] = [
        ModelShutdownRecord.model_validate_json(value)
        for topic, value in sent
        if topic == SHUTDOWN_RECORD_TOPIC
    ]
    assert shutdown.correlation_id == run_b
    assert shutdown.failure_class == "runtime_shutdown"
