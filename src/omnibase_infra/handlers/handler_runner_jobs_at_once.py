# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""How many test jobs run at once on a lab machine is a settings store value (OMN-26093).

Every runner takes one job at a time, so the number of jobs at once on a host is the number of its runners that run.
For a fleet row that sets ``jobs_at_once_from_store``, that number is read from the settings store under
``<HOST>_RUNNER_JOBS_AT_ONCE``, ``<HOST>`` being the host's own store key prefix (OMN-24239). The general pool gets
what the host's further pools leave, and at least one general runner must run. No file holds the number: a store that
cannot answer, or a number the declared runner services cannot make, refuses by that name and nothing is deployed.
The pool's ``expected_count`` is then only the number of runner services its Compose file declares. A deploy does not
stop runners, so a value that leaves some of them running above it is refused and names them.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import yaml

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_runner_fleet_store_settings import (
    ModelRunnerFleetStoreSettings,
)
from omnibase_infra.models.model_runner_jobs_at_once_request import (
    ModelRunnerJobsAtOnceRequest,
)
from omnibase_infra.models.model_runner_jobs_at_once_result import (
    ModelRunnerJobsAtOnceResult,
)
from omnibase_infra.observability.runner_health.model_runner_fleet_host import (
    ModelRunnerFleetHost,
)

_SETTING = "RUNNER_JOBS_AT_ONCE"
#: The line the host prints when its store reader fails, so no value from a failed read is used.
_UNREAD = "store_read_failed"
_READER = '"$HOME"/.omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py'
_IDENTITY = '"$HOME"/.omnibase/.env'


_RUNNING = (
    'PATH="/usr/local/bin:/opt/homebrew/bin:$PATH" '
    "docker ps --filter status=running --filter status=restarting --format '{{.Names}}'"
)


def remote_read(timeout_seconds: int) -> str:
    """The script run on the host: name its store key, then read that key with the host's own identity."""
    key = f"${{p}}_{_SETTING}"
    return (
        ModelRunnerFleetStoreSettings().host_prefix_script(_IDENTITY)
        + f'echo "key={key}"; python3 {_READER} --folder /shared/env --timeout-seconds {timeout_seconds} '
        f'{_IDENTITY} "{_SETTING}={key}" || echo "{_UNREAD}=1"'
    )


class HandlerRunnerJobsAtOnce:
    """Answer the runner count a deploy stands up on one declared host."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def _remote(self, host: str, command: str, timeout: int) -> str:
        """Run one command on a declared host: its stdout, or OSError or TimeoutError when it cannot."""
        process = await asyncio.create_subprocess_exec(
            "ssh",
            "--",
            host,
            command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise
        if process.returncode:
            raise OSError(f"SSH exited {process.returncode}")
        return stdout.decode()

    async def handle(
        self, request: ModelRunnerJobsAtOnceRequest
    ) -> ModelRunnerJobsAtOnceResult:
        document = yaml.safe_load(request.fleet_config.read_text(encoding="utf-8"))
        row = ModelRunnerFleetHost.model_validate(
            next(r for r in document["hosts"] if r["host"] == request.host)
        )
        if request.pool:
            declared = next(
                p for p in row.pools if p.runner_name_prefix == request.pool
            ).expected_count
            return ModelRunnerJobsAtOnceResult(declared=declared, count=declared)
        declared = row.expected_count
        if not row.jobs_at_once_from_store:
            return ModelRunnerJobsAtOnceResult(declared=declared, count=declared)
        try:
            output = await self._remote(
                row.host,
                remote_read(request.store_timeout_seconds),
                request.ssh_timeout_seconds,
            )
        except (OSError, TimeoutError):
            output = ""
        answer = dict(
            line.removeprefix("export ").split("=", 1)
            for line in output.splitlines()
            if "=" in line
        )
        key = answer.get("key", f"<HOST>_{_SETTING}")
        value = answer.get(_SETTING, "").strip("'")
        if _UNREAD in answer or not value.isdigit():
            raise ValueError(
                f"settings store folder /shared/env gave no whole number for {key}; host {row.host} takes its jobs "
                "at once from it. Nothing was changed."
            )
        others = sum(pool.expected_count for pool in row.pools)
        jobs = int(value)
        if not others < jobs <= others + declared:
            raise ValueError(
                f"{key}={jobs} cannot be run on host {row.host}: its further pools hold {others} runners and its "
                f"general pool declares {declared}, so the value is {others + 1} to {others + declared}. "
                "Nothing was changed."
            )
        surplus = [
            f"{row.runner_name_prefix}-{n}"
            for n in range(jobs - others + 1, declared + 1)
        ]
        if surplus:
            await self._refuse_running(
                row.host, surplus, f"{key}={jobs}", request.ssh_timeout_seconds
            )
        return ModelRunnerJobsAtOnceResult(
            declared=declared, count=jobs - others, store_key=key
        )

    async def _refuse_running(
        self, host: str, surplus: list[str], setting: str, timeout_seconds: int
    ) -> None:
        """Refuse while a runner above the stored value runs, or while the host cannot say whether one does."""
        try:
            output = await self._remote(host, _RUNNING, timeout_seconds)
        except (OSError, TimeoutError) as exc:
            raise ValueError(
                f"{setting} leaves runners surplus on host {host} and its running containers could not be read. "
                "Nothing was changed."
            ) from exc
        running = sorted(set(surplus) & set(output.split()))
        if running:
            raise ValueError(
                f"{setting} is below what runs on host {host}: {', '.join(running)} still take jobs. Stop each one "
                "between jobs, then deploy again. Nothing was changed."
            )


__all__ = ["HandlerRunnerJobsAtOnce", "remote_read"]
