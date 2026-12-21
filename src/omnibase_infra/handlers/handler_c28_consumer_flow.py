# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Run the C28 consumer-flow check and report its verdict (OMN-26963).

Docker access (and a replay) runs the probe script the chain-canary C28 workflow runs, so
the scheduled node and the workflow grade identically. Bus access (OMN-28024) reads the lane
in this process through the bus reader, the HTTP client and the database reader the runtime's
container hands the handler, for a runtime with no container runtime socket. Only a pass
reads success; a check that could not look is ``could_not_run``, never a pass.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from omnibase_core.container import ModelONEXContainer
from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.handlers._c28_bus_observer import (
    ConsumerFlowBusObserver,
    grade_consumer_flow_bus,
)
from omnibase_infra.handlers._c28_lane_readers import resolve_c28_lane_readers
from omnibase_infra.handlers._probe_record_runner import run_probe
from omnibase_infra.models.model_c28_consumer_flow_request import (
    ModelC28ConsumerFlowRequest,
)
from omnibase_infra.models.model_c28_consumer_flow_result import (
    ModelC28ConsumerFlowResult,
)
from omnibase_infra.nodes.node_board_probe_effect.handlers._error_consumer_flow_input import (
    ConsumerFlowInputError,
)
from omnibase_infra.nodes.node_board_probe_effect.models import EnumBoardProbeOutcome
from omnibase_infra.nodes.node_board_probe_effect.models.model_consumer_flow_request import (
    ModelConsumerFlowRequest,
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


def _could_not_run(reason: str) -> ModelC28ConsumerFlowResult:
    return ModelC28ConsumerFlowResult(
        success=False, outcome="could_not_run", error_message=reason
    )


class HandlerC28ConsumerFlow:
    """Grade C28 over the lane; only a pass reads success."""

    def __init__(self, container: ModelONEXContainer) -> None:
        self._container = container

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def handle(
        self, request: ModelC28ConsumerFlowRequest
    ) -> ModelC28ConsumerFlowResult:
        if request.lane_access == "bus" and not request.replay_path:
            return await self._handle_bus(request)
        # The probe runs for minutes; off the loop, so the runtime's health probe and
        # every other node keep running while it does (OMN-28024).
        run = await asyncio.to_thread(
            run_probe,
            _probe_argv(request),
            record_path=request.record_path,
            timeout_seconds=request.timeout_seconds,
            label="C28",
        )
        if run.record is None or run.could_not_run:
            detail = str((run.record or {}).get("detail", ""))
            return _could_not_run(
                run.failure or detail or f"probe exit {run.returncode}"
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

    async def _handle_bus(
        self, request: ModelC28ConsumerFlowRequest
    ) -> ModelC28ConsumerFlowResult:
        try:
            flow_request = ModelConsumerFlowRequest(
                subject_lane=request.compose_project,
                compose_project=request.compose_project,
                base_url=request.base_url,
            )
        except ValidationError as exc:
            return _could_not_run(f"C28 request names no readable lane: {exc}")
        try:
            readers = await resolve_c28_lane_readers(
                self._container, request.bus_access
            )
        except ConsumerFlowInputError as exc:
            return _could_not_run(f"C28 lane readers unavailable: {exc}")
        target = ConsumerFlowBusObserver(readers=readers, access=request.bus_access)
        try:
            observation = await asyncio.wait_for(
                target.observe(flow_request), timeout=request.timeout_seconds
            )
        except TimeoutError:
            return _could_not_run(
                f"C28 bus check did not finish in {request.timeout_seconds:.0f}s"
            )
        graded = grade_consumer_flow_bus(flow_request, observation)
        if request.record_path:
            Path(request.record_path).write_text(
                json.dumps(
                    {
                        "version": 1,
                        "criterion": "C28",
                        "lane_access": "bus",
                        "result": graded.model_dump(mode="json"),
                        "observation": observation.model_dump(mode="json"),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        if graded.outcome is EnumBoardProbeOutcome.INDETERMINATE:
            return _could_not_run("; ".join(graded.reasons))
        passed = graded.outcome is EnumBoardProbeOutcome.PASS
        detail = "; ".join(graded.reasons)
        return ModelC28ConsumerFlowResult(
            success=passed,
            outcome="pass" if passed else "fail",
            detail=detail,
            failures=() if passed else graded.reasons,
            error_message=None if passed else detail,
        )
