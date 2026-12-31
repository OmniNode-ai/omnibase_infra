# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The routed commands file the no-job-record alarm polls (OMN-26485).

A deploy agent that drops a command routed to itself (the 2026-11-22 incident: a
signature it could not verify) writes no job record. ``record`` keeps one line for that
command so the alarm has something to find; ``read`` returns this instance's lines with
the agent's job records; ``prune`` drops this instance's finished lines.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import ValidationError

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_job_record import ModelJobRecord
from omnibase_infra.models.model_routed_command import ModelRoutedCommand
from omnibase_infra.models.model_routed_command_file_request import (
    ModelRoutedCommandFileRequest,
)
from omnibase_infra.models.model_routed_command_file_result import (
    ModelRoutedCommandFileResult,
)

logger = logging.getLogger(__name__)


def _command(line: str) -> ModelRoutedCommand | None:
    try:
        return ModelRoutedCommand.model_validate_json(line)
    except ValidationError:
        return None


class HandlerRoutedCommandFile:
    """Record, read and prune the routed commands of one deploy-agent instance."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    def handle(
        self, request: ModelRoutedCommandFileRequest
    ) -> ModelRoutedCommandFileResult:
        path = request.state_dir / request.commands_file
        if request.operation == "record":
            self._record(path, request)
            return ModelRoutedCommandFileResult()
        lines = (
            path.read_text(encoding="utf-8").splitlines(keepends=True)
            if path.is_file()
            else []
        )
        if request.operation == "prune":
            self._prune(path, lines, request)
            return ModelRoutedCommandFileResult()
        return ModelRoutedCommandFileResult(
            commands=tuple(
                command
                for line in lines
                if (command := _command(line)) is not None
                and command.instance == request.instance
            ),
            job_records=self._job_records(request.state_dir),
        )

    @staticmethod
    def _record(path: Path, request: ModelRoutedCommandFileRequest) -> None:
        # The payload is unauthenticated: a line it cannot fill is refused by the model.
        command = ModelRoutedCommand.model_validate(
            {
                "correlation_id": request.payload.get("correlation_id"),
                "instance": request.instance,
                "runtime_lane": request.payload.get("runtime_lane"),
                "requested_by": request.payload.get("requested_by"),
                "routed_at": request.now,
            }
        )
        with path.open("a", encoding="utf-8") as handle:
            handle.write(command.model_dump_json() + "\n")

    @staticmethod
    def _prune(
        path: Path, lines: list[str], request: ModelRoutedCommandFileRequest
    ) -> None:
        # Another instance's lines and unparseable lines stay.
        kept = [
            line
            for line in lines
            if (command := _command(line)) is None
            or command.instance != request.instance
            or command.correlation_id in request.keep
        ]
        if len(kept) == len(lines):
            return
        partial = path.with_name(f"{path.name}.tmp")
        partial.write_text("".join(kept), encoding="utf-8")
        partial.replace(path)

    @staticmethod
    def _job_records(state_dir: Path) -> tuple[ModelJobRecord, ...]:
        records = []
        for path in sorted(state_dir.glob("*.json")):
            try:
                records.append(
                    ModelJobRecord.model_validate_json(path.read_text(encoding="utf-8"))
                )
            except (ValidationError, OSError):
                continue
        return tuple(records)
