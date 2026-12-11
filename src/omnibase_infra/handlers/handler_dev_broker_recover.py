# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Recover a saturated dev broker without a bus publish (OMN-27398).

THE FAILURE
-----------
On 2026-12-11 the dev broker's healthcheck read NOT_READY (``group_not_synced``) with a
1277-task queue; the dev deploy job failed on its post-build ledger write, and a re-trigger
of the deploy agent hung on publish. The only broker path was a ``scope=core`` deploy
agent command, which needs a working publish, so a saturated broker could not be recovered
through a declared path.

THE ACTION
----------
The deploy agent's idle tick reads a local trigger file (see the node's ``check_broker_recover``
caller) and hands the request here. This restarts the dev broker container and waits until
its docker health reads ``healthy``. Only the dev lane is recovered: any other lane is refused
with ``DevBrokerRecoverRefusedError`` before docker is touched. A broker that is not healthy
within the declared bound raises ``DevBrokerRecoverNotHealthyError``. The container name and the
bounds are the node contract's settings, never literals here.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable, Mapping

from pydantic import JsonValue

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_dev_broker_recover_request import (
    ModelDevBrokerRecoverRequest,
)
from omnibase_infra.models.model_dev_broker_recover_result import (
    ModelDevBrokerRecoverResult,
)

Runner = Callable[..., "subprocess.CompletedProcess[str]"]

_DEV_LANE = "dev"


class DevBrokerRecoverRefusedError(RuntimeError):
    """The trigger names a lane whose broker this action never restarts."""


class DevBrokerRecoverNotHealthyError(RuntimeError):
    """The broker was restarted and did not read healthy within the declared bound."""


def _docker(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=False
    )


class HandlerDevBrokerRecover:
    """Restart the dev broker and wait for its health (contract-bound; docker is injected)."""

    def __init__(
        self,
        *,
        settings: Mapping[str, JsonValue],
        run: Runner = _docker,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._run = run
        self._sleep = sleep
        self._now = now

    @property
    def handler_type(self) -> EnumHandlerType:
        """Return the infrastructure handler role."""
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """Return the effect category: this restarts a container."""
        return EnumHandlerTypeCategory.EFFECT

    def handle(
        self, request: ModelDevBrokerRecoverRequest
    ) -> ModelDevBrokerRecoverResult:
        if request.runtime_lane != _DEV_LANE:
            raise DevBrokerRecoverRefusedError(
                f"broker recovery restarts the dev lane's broker only, not "
                f"{request.runtime_lane!r}"
            )
        container = str(self._settings["dev_broker_container"])
        health_timeout = float(
            str(self._settings["broker_recover_health_timeout_seconds"])
        )
        poll = float(str(self._settings["broker_recover_poll_seconds"]))
        docker_timeout = int(
            str(self._settings["broker_recover_docker_timeout_seconds"])
        )
        restart = self._run(["docker", "restart", container], timeout=docker_timeout)
        if restart.returncode != 0:
            raise DevBrokerRecoverNotHealthyError(
                f"docker restart of {container} exited {restart.returncode}"
            )
        started = self._now()
        while True:
            inspect = self._run(
                [
                    "docker",
                    "inspect",
                    "--format",
                    "{{.State.Health.Status}}",
                    container,
                ],
                timeout=docker_timeout,
            )
            health = inspect.stdout.strip() if inspect.returncode == 0 else "unreadable"
            waited = self._now() - started
            if health == "healthy":
                return ModelDevBrokerRecoverResult(
                    container=container, health=health, waited_seconds=waited
                )
            if waited >= health_timeout:
                raise DevBrokerRecoverNotHealthyError(
                    f"{container} read {health} after {int(waited)}s"
                )
            self._sleep(poll)
