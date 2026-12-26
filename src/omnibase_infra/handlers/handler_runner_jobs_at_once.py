# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""How many test jobs run at once on a lab machine is a settings store value (OMN-26093).

Every runner takes one job at a time, so the number of jobs at once on a host is the number of its runners that run.
For a general pool named in ``node_deploy_runners``'s ``runner_jobs_at_once.pools_from_store``, that number is read from
the settings store under ``<HOST>_RUNNER_JOBS_AT_ONCE``, ``<HOST>`` being the host's own store key prefix (OMN-24239).
The general pool gets what the host's further pools leave. No file holds the number: a store that cannot answer, or a
number the declared runner services cannot make, refuses by that name and nothing is deployed. The pool's
``expected_count`` is then only the number of runner services its Compose file declares.
"""

from __future__ import annotations

import subprocess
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
_READER = '"$HOME"/.omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py'
_IDENTITY = '"$HOME"/.omnibase/.env'


def remote_read(timeout_seconds: int) -> str:
    """The script run on the host: name its store key, then read that key with the host's own identity."""
    key = f"${{p}}_{_SETTING}"
    return (
        ModelRunnerFleetStoreSettings().host_prefix_script(_IDENTITY)
        + f'echo "key={key}"; python3 {_READER} --folder /shared/env --timeout-seconds {timeout_seconds} '
        f'{_IDENTITY} "{_SETTING}={key}"'
    )


class HandlerRunnerJobsAtOnce:
    """Answer the runner count a deploy stands up on one declared host."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    def handle(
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
        if row.runner_name_prefix not in request.pools_from_store:
            return ModelRunnerJobsAtOnceResult(declared=declared, count=declared)
        done = subprocess.run(
            ["ssh", row.host, remote_read(request.store_timeout_seconds)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        answer = dict(
            line.removeprefix("export ").split("=", 1)
            for line in done.stdout.splitlines()
            if "=" in line
        )
        key = answer.get("key", f"<HOST>_{_SETTING}")
        value = answer.get(_SETTING, "").strip("'")
        if done.returncode or not value.isdigit():
            raise ValueError(
                f"settings store folder /shared/env gave no whole number for {key}; host {row.host} takes its jobs "
                "at once from it. Nothing was changed."
            )
        others = sum(pool.expected_count for pool in row.pools)
        jobs = int(value)
        if not others <= jobs <= others + declared:
            raise ValueError(
                f"{key}={jobs} cannot be run on host {row.host}: its further pools hold {others} runners and its "
                f"general pool declares {declared}, so the value is {others} to {others + declared}. "
                "Nothing was changed."
            )
        return ModelRunnerJobsAtOnceResult(
            declared=declared, count=jobs - others, store_key=key
        )


__all__ = ["HandlerRunnerJobsAtOnce", "remote_read"]
