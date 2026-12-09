# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Run the C11 negative-paths probe and report its verdict (OMN-26963).

The probe is the one the chain-canary C11 workflow runs, so the scheduled node
and the workflow grade identically.
"""

from __future__ import annotations

import sys

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.handlers._canary_gateway_setting import unset_message
from omnibase_infra.handlers._probe_record_runner import run_probe
from omnibase_infra.models.model_c11_negative_paths_request import (
    ModelC11NegativePathsRequest,
)
from omnibase_infra.models.model_c11_negative_paths_result import (
    ModelC11NegativePathsResult,
)


def _probe_argv(request: ModelC11NegativePathsRequest) -> list[str]:
    argv = [sys.executable, request.probe_script]
    if request.replay_path:
        return [*argv, "--replay", request.replay_path]
    return [
        *argv,
        "--base-url",
        request.base_url,
        "--credential-env",
        request.credential_ref,
        "--other-tenant-slug",
        request.other_tenant_slug,
        "--timeout",
        str(request.request_timeout_seconds),
    ]


class HandlerC11NegativePaths:
    """Grade C11 by running its probe; only a pass reads success."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def handle(
        self, request: ModelC11NegativePathsRequest
    ) -> ModelC11NegativePathsResult:
        if not request.replay_path and not request.base_url:
            return ModelC11NegativePathsResult(
                success=False,
                outcome="could_not_run",
                error_message=unset_message("C11"),
            )
        run = run_probe(
            _probe_argv(request),
            record_path=request.record_path,
            timeout_seconds=request.timeout_seconds,
            label="C11",
        )
        if run.record is None or run.could_not_run:
            detail = str((run.record or {}).get("detail", ""))
            return ModelC11NegativePathsResult(
                success=False,
                outcome="could_not_run",
                error_message=run.failure or detail or f"probe exit {run.returncode}",
            )
        detail = str(run.record.get("detail", ""))
        raw_failures = run.record.get("failures")
        failures = (
            tuple(str(item) for item in raw_failures)
            if isinstance(raw_failures, list)
            else ()
        )
        return ModelC11NegativePathsResult(
            success=run.passed,
            outcome="pass" if run.passed else "fail",
            detail=detail,
            failures=failures,
            error_message=None
            if run.passed
            else detail or f"verdict {run.record.get('verdict')}",
        )
