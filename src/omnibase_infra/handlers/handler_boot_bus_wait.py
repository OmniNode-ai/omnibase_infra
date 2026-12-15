# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Waits for the bus after a boot that died on it, without counting the boot [OMN-27556].

The bounded restart (OMN-18550) counted every failing exit, so a bus that stayed down
for five restarts parked the container for good although nothing was wrong with the
build. A cause that names an unreachable bus (``Errno 101``, ``Network is unreachable``,
``heartbeat_publish_failed``) is waited out here with exponential backoff, capped, until
one TCP connect to the first bootstrap server succeeds. The wait has no bound by
design: the bound exists for a build that cannot boot. With no bootstrap server declared
there is nothing to probe, so the wait is one backoff step.
"""

from __future__ import annotations

import socket
import sys
import time
from collections.abc import Callable

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.health.model_boot_bus_wait_request import (
    ModelBootBusWaitRequest,
)
from omnibase_infra.models.health.model_boot_bus_wait_result import (
    ModelBootBusWaitResult,
)
from omnibase_infra.models.health.model_runtime_boot_failed_event import (
    ModelRuntimeBootFailedEvent,
)

_PARK_SLEEP_SECONDS: float = 3600.0

BUS_UNREACHABLE_MARKERS: tuple[str, ...] = (
    "Errno 101",
    "Network is unreachable",
    "heartbeat_publish_failed",
)


def _tcp_answers(host: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _echo_err(message: str) -> None:
    sys.stderr.write(f"{message}\n")
    sys.stderr.flush()


def park(event: ModelRuntimeBootFailedEvent) -> int:
    """Stop retrying: report why, then idle so the restart policy has nothing to relaunch.

    Exiting would hand the container straight back to its restart policy, which
    relaunches on any exit under ``unless-stopped``. Idling leaves no health
    endpoint, so the container reads unhealthy. ``SIGTERM`` ends it as usual; a
    new image (new source hash) or removing the ledger lets the next start boot.
    """
    _echo_err(
        "[entrypoint] RETRIES EXHAUSTED: "
        f"{event.consecutive_failures} consecutive failing boots of "
        f"{event.runtime_source_hash} (declared bound {event.max_consecutive_failures}); "
        f"last exit {event.exit_code}; cause: {event.cause}"
    )
    _echo_err(
        "[entrypoint] not booting again: recreate the container (a redeploy does), "
        "or remove boot_failures/ from the state directory, to retry"
    )
    while True:
        time.sleep(_PARK_SLEEP_SECONDS)


class HandlerBootBusWait:
    """Back off until the bus answers when a boot's cause is an unreachable bus."""

    sleep: Callable[[float], None] | None = None
    probe: Callable[[str, int, float], bool] = staticmethod(_tcp_answers)

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    def handle(self, request: ModelBootBusWaitRequest) -> ModelBootBusWaitResult:
        if not any(marker in request.cause for marker in BUS_UNREACHABLE_MARKERS):
            return ModelBootBusWaitResult(bus_unreachable=False)
        sleep = time.sleep if self.sleep is None else self.sleep
        host, _, port = request.bootstrap_servers.split(",")[0].strip().rpartition(":")
        delay, probes = request.first_delay_seconds, 0
        while True:
            sleep(delay)
            if not (host and port.isdigit()):
                break
            probes += 1
            if self.probe(host, int(port), request.connect_timeout_seconds):
                break
            delay = min(delay * 2, request.max_delay_seconds)
        return ModelBootBusWaitResult(bus_unreachable=True, probes=probes)


__all__: list[str] = ["BUS_UNREACHABLE_MARKERS", "HandlerBootBusWait", "park"]
