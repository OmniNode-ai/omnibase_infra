# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The boot bus wait probes a real TCP endpoint, not a scripted probe (OMN-27556).

The unit tests script the probe. Here the handler runs with its production probe against
a real loopback socket: a port nobody listens on is waited out with doubling backoff until
a listener appears, and a listener that is already up ends the wait after one step.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from contextlib import closing, contextmanager

import pytest

from omnibase_infra.handlers.handler_boot_bus_wait import HandlerBootBusWait
from omnibase_infra.models.health.model_boot_bus_wait_request import (
    ModelBootBusWaitRequest,
)
from omnibase_infra.models.health.model_boot_bus_wait_result import (
    ModelBootBusWaitResult,
)

pytestmark = [pytest.mark.integration]

_BUS_CAUSE = "[Errno 101] Network is unreachable"


@contextmanager
def _free_port() -> Iterator[int]:
    with closing(socket.socket()) as probe:
        probe.bind(("127.0.0.1", 0))
        yield int(probe.getsockname()[1])


def _request(port: int) -> ModelBootBusWaitRequest:
    return ModelBootBusWaitRequest(
        cause=_BUS_CAUSE,
        bootstrap_servers=f"127.0.0.1:{port}",
        connect_timeout_seconds=1.0,
    )


def test_boot_bus_wait_returns_after_one_step_when_listener_is_up() -> None:
    sleeps: list[float] = []
    with closing(socket.socket()) as bus:
        bus.bind(("127.0.0.1", 0))
        bus.listen()
        handler = HandlerBootBusWait()
        handler.sleep = sleeps.append

        result = handler.handle(_request(int(bus.getsockname()[1])))

    assert result == ModelBootBusWaitResult(bus_unreachable=True, probes=1)
    assert sleeps == [2.0]


def test_boot_bus_wait_backs_off_until_a_listener_appears() -> None:
    sleeps: list[float] = []
    bus = socket.socket()
    try:
        with _free_port() as port:
            pass  # the port is released here; nothing listens until the third sleep

        def sleep(delay: float) -> None:
            sleeps.append(delay)
            if len(sleeps) == 3:
                bus.bind(("127.0.0.1", port))
                bus.listen()

        handler = HandlerBootBusWait()
        handler.sleep = sleep

        result = handler.handle(_request(port))
    finally:
        bus.close()

    assert result == ModelBootBusWaitResult(bus_unreachable=True, probes=3)
    assert sleeps == [2.0, 4.0, 8.0]


def test_boot_bus_wait_control_other_cause_does_not_probe() -> None:
    """Positive control: a cause that is not the bus returns at once."""
    sleeps: list[float] = []
    handler = HandlerBootBusWait()
    handler.sleep = sleeps.append

    result = handler.handle(
        ModelBootBusWaitRequest(cause="bad contract", bootstrap_servers="127.0.0.1:1")
    )

    assert result.bus_unreachable is False
    assert sleeps == []
