# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Run the C28 consumer-flow probe and report its verdict (OMN-26963).

The probe is the one the chain-canary C28 workflow runs, so the scheduled node
and the workflow grade identically. Only a pass reads success; a probe that
could not look is ``could_not_run``, never a pass.
"""

from __future__ import annotations

import sys

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.handlers._probe_record_runner import run_probe
from omnibase_infra.models.model_c28_consumer_flow_request import (
    ModelC28ConsumerFlowRequest,
)
from omnibase_infra.models.model_c28_consumer_flow_result import (
    ModelC28ConsumerFlowResult,
)


def _probe_argv(request: ModelC28ConsumerFlowRequest) -> list[str]:
    argv = [sys.executable, request.probe_script]
    if request.replay_path:
        return [*argv, "--replay", request.replay_path]
    return [
        *argv,
        "--compose-project",
        request.compose_project,
        "--base-url",
        request.base_url,
        "--docker-bin",
        request.docker_bin,
    ]


class HandlerC28ConsumerFlow:
    """Grade C28 by running its probe; only a pass reads success."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def handle(
        self, request: ModelC28ConsumerFlowRequest
    ) -> ModelC28ConsumerFlowResult:
        run = run_probe(
            _probe_argv(request),
            record_path=request.record_path,
            timeout_seconds=request.timeout_seconds,
            label="C28",
        )
        if run.record is None or run.could_not_run:
            detail = str((run.record or {}).get("detail", ""))
            return ModelC28ConsumerFlowResult(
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
        return ModelC28ConsumerFlowResult(
            success=run.passed,
            outcome="pass" if run.passed else "fail",
            detail=detail,
            failures=failures,
            error_message=None
            if run.passed
            else detail or f"verdict {run.record.get('verdict')}",
        )
