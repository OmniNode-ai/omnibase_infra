# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Give a dev recreate the time the runtime's shutdown drain needs (OMN-27109).

The kernel drains its bus, up to the bound the settings store holds, before it
stops the runtime. Compose kills a container ``stop_grace_period`` after
SIGTERM, so a stored bound longer than that grace was cut off by the recreate.
The deploy agent loads this module from its own checkout, as it loads the boot
guard whose ``run_compose_up_steps`` this wraps.
"""

from __future__ import annotations

import importlib
import logging
import math
import subprocess
from collections.abc import Callable, Mapping, Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Final

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory

if TYPE_CHECKING:
    from omnibase_infra.models.coding_agent.model_subprocess_outcome import (
        ModelSubprocessOutcome,
    )
    from omnibase_infra.models.model_recreate_stop_drain_request import (
        ModelRecreateStopDrainRequest,
    )
    from omnibase_infra.models.model_recreate_stop_drain_result import (
        ModelRecreateStopDrainResult,
    )

logger = logging.getLogger(__name__)

# Run inside the running runtime, which holds the store identity, so the
# recreate reads the same record its bus read. Not the bound itself.
STORED_DRAIN_READ_SCRIPT: Final = """\
import asyncio

from omnibase_infra.models.event_bus.model_shutdown_drain_setting import (
    ModelShutdownDrainSetting,
)

setting = asyncio.run(ModelShutdownDrainSetting.read())
print(f"drain_seconds={'' if setting is None else setting.drain_seconds}")
"""
_DRAIN_PREFIX: Final = "drain_seconds="
# ``docker compose``'s stop grace for a service that declares none.
_COMPOSE_DEFAULT_STOP_GRACE_SECONDS: Final = 10


class HandlerRecreateStopDrain:
    """The ``recreate_stop_drain`` operation of ``node_dev_boot_guard_effect``."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    def handle(
        self, request: ModelRecreateStopDrainRequest
    ) -> ModelRecreateStopDrainResult:
        """Read the stored drain bound of the lane's running runtime.

        Needs the deploy agent's package, so it answers only on a deploy host.
        The result model is loaded here because the standalone agent imports
        this module from files and does not load it.
        """
        execution = importlib.import_module("deploy_agent.executor")
        result = importlib.import_module(
            "omnibase_infra.models.model_recreate_stop_drain_result"
        )
        response: ModelRecreateStopDrainResult = result.ModelRecreateStopDrainResult(
            drain_seconds=self.read_stored_drain_seconds(
                execution.EnumRuntimeLane(request.lane), execution=execution
            )
        )
        return response

    def read_stored_drain_seconds(
        self, lane: str, *, execution: ModuleType
    ) -> float | None:
        """Return the drain bound the settings store holds for the running runtime.

        ``None`` leaves each service on its declared ``stop_grace_period``: the
        store holds no record, or the running runtime could not be asked
        (logged). A deploy never fails on this read, because a runtime that
        cannot answer is often the one the deploy is replacing.
        """
        return self.read_container_drain_seconds(
            execution._health_target_container(lane, "omninode-runtime"),
            run=execution._run,
            timeout=execution.CONTAINER_VERIFY_TIMEOUT_SECONDS,
        )

    def read_container_drain_seconds(
        self,
        container: str,
        *,
        run: Callable[..., subprocess.CompletedProcess[str]],
        timeout: int,
    ) -> float | None:
        """Return the stored drain bound one running runtime container reads."""
        try:
            result = run(
                ["docker", "exec", container, "python", "-c", STORED_DRAIN_READ_SCRIPT],
                timeout=timeout,
            )
            lines = result.stdout.splitlines() if result.returncode == 0 else []
            values = [
                line.removeprefix(_DRAIN_PREFIX)
                for line in lines
                if line.startswith(_DRAIN_PREFIX)
            ]
            if values == [""]:
                return None
            if values:
                return float(values[-1])
            failure = f"exit {result.returncode}"
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            failure = type(exc).__name__
        logger.warning(
            "Stored drain bound unread from %s (%s); the recreate stops each "
            "service on its declared stop_grace_period (OMN-27109)",
            container,
            failure,
        )
        return None

    def drain_stop_timeout(
        self,
        step: list[str],
        drain_seconds: float,
        *,
        lane: str,
        execution: ModuleType,
        compose_files: Sequence[str] = (),
    ) -> int:
        """Return how long this ``up`` gives the containers it replaces to stop.

        The runtime drains its bus for ``drain_seconds`` before the teardown the
        declared ``stop_grace_period`` covers, so the two add up. An ``up`` that
        names no service can replace any of them.
        """
        budget = importlib.import_module("deploy_agent.compose_budget")
        declared = execution._read_compose_services(
            tuple(compose_files) or execution.lane_config_for(lane).compose_files
        )
        named = [word for word in step if word in declared] or list(declared)
        longest = _COMPOSE_DEFAULT_STOP_GRACE_SECONDS
        for name in named:
            grace = declared[name].get("stop_grace_period")
            if grace is not None:
                longest = max(longest, budget.parse_compose_duration(grace))
        return math.ceil(drain_seconds) + longest

    def stop_seconds(
        self, step: list[str], *, lane: str, execution: ModuleType
    ) -> int | None:
        """Return the stop timeout a dev replacement of ``step`` needs, if any.

        ``None`` for every other lane and when no stored bound can be read: the
        declared ``stop_grace_period`` then stays in force.
        """
        if lane != execution.EnumRuntimeLane.DEV:
            return None
        drain = self.read_stored_drain_seconds(lane, execution=execution)
        if drain is None:
            return None
        return self.drain_stop_timeout(step, drain, lane=lane, execution=execution)

    def with_stop_timeout(self, argv: list[str], stop: int) -> list[str]:
        """Return the compose ``up`` argv with ``--timeout`` after ``-d``."""
        at = argv.index("-d") + 1
        logger.info("compose up stop timeout %ds for the stored drain bound", stop)
        return [*argv[:at], "--timeout", str(stop), *argv[at:]]

    def run_recreate(
        self,
        argv: list[str],
        *,
        timeout: int,
        lane: str,
        services: Sequence[str],
        execution: ModuleType,
        removed: list[str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run ``run_compose_recreate`` with the drain on top of the stop grace."""
        stop = self.stop_seconds(argv, lane=lane, execution=execution)
        if stop is not None:
            argv = self.with_stop_timeout(argv, stop)
            timeout += stop
        result: subprocess.CompletedProcess[str] = execution.run_compose_recreate(
            argv,
            timeout=timeout,
            lane=lane,
            services=services,
            env=execution._compose_env(),
            removed=removed,
        )
        return result

    def run_compose_up_steps(
        self,
        steps: list[list[str]],
        timeout: int,
        *,
        rolling: bool,
        lane: str,
        execution: ModuleType,
        extra_env: Mapping[str, str] | None = None,
    ) -> tuple[ModelSubprocessOutcome, Exception | None]:
        """Run the boot guard's compose steps, the drain on top of the stop grace.

        Only the dev lane, and only with a stored bound, differs from the guard:
        each ``up`` carries ``--timeout``, and its ceiling covers that stop on
        top of the longer of the phase budget and the replacement's health wait.
        """
        guard = execution.load_dev_boot_guard()
        drain_seconds = (
            execution.load_dev_boot_guard(
                "handler_recreate_stop_drain"
            ).read_stored_drain_seconds(lane, execution=execution)
            if lane is execution.EnumRuntimeLane.DEV
            else None
        )
        if drain_seconds is None:
            outcome: tuple[ModelSubprocessOutcome, Exception | None] = (
                guard.run_compose_up_steps(
                    steps,
                    timeout,
                    rolling=rolling,
                    lane=lane,
                    execution=execution,
                    extra_env=extra_env,
                )
            )
            return outcome
        for declared_step in steps:
            stop = self.drain_stop_timeout(
                declared_step, drain_seconds, lane=lane, execution=execution
            )
            ceiling = timeout
            if rolling:
                wait = execution.runtime_health_probe_budget(lane, declared_step[-1])
                ceiling = max(
                    timeout, wait + execution.RUNTIME_HEALTH_PROBE_TIMEOUT_SECONDS
                )
            step = list(declared_step)
            at = step.index("-d") + 1
            step[at:at] = ["--timeout", str(stop)]
            logger.info(
                "compose up stop timeout %ds for stored drain bound %.1fs",
                stop,
                drain_seconds,
            )
            outcome = guard.run_compose_up_steps(
                [step],
                ceiling + stop,
                rolling=rolling,
                lane=lane,
                execution=execution,
                extra_env=extra_env,
            )
            if outcome[0].returncode != 0:
                break
        return outcome


def read_stored_drain_seconds(lane: str, *, execution: ModuleType) -> float | None:
    """Module seam the standalone deploy agent calls."""
    return HandlerRecreateStopDrain().read_stored_drain_seconds(
        lane, execution=execution
    )


def run_recreate(
    argv: list[str],
    *,
    timeout: int,
    lane: str,
    services: Sequence[str],
    execution: ModuleType,
    removed: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Module seam the standalone deploy agent calls."""
    return HandlerRecreateStopDrain().run_recreate(
        argv,
        timeout=timeout,
        lane=lane,
        services=services,
        execution=execution,
        removed=removed,
    )


def run_compose_up_steps(
    steps: list[list[str]],
    timeout: int,
    *,
    rolling: bool,
    lane: str,
    execution: ModuleType,
    extra_env: Mapping[str, str] | None = None,
) -> tuple[ModelSubprocessOutcome, Exception | None]:
    """Module seam the standalone deploy agent calls."""
    return HandlerRecreateStopDrain().run_compose_up_steps(
        steps,
        timeout,
        rolling=rolling,
        lane=lane,
        execution=execution,
        extra_env=extra_env,
    )
