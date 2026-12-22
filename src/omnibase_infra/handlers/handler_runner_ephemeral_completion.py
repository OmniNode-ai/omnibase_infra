# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Tell which throwaway runners registered, took their job and exited 0 (OMN-28147).

GitHub deletes an ephemeral runner when its job ends, so the registry can never
read it ``online`` again. The evidence left is on the runner host: the container
exited 0 and its log holds the line the entrypoint prints only after it
registered and its listener ended on its own. A stop or a supervised kill also
exits without that line, so an exit code alone is not success.

The handler does no I/O: ``scripts/deploy-runners.sh`` reads the host and the
command line entry, ``nodes/node_deploy_runners/runtime_runner_ephemeral_completion.py``,
passes what it read.
"""

from __future__ import annotations

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_runner_ephemeral_completion_request import (
    ModelRunnerEphemeralCompletionRequest,
)
from omnibase_infra.models.model_runner_ephemeral_completion_result import (
    ModelRunnerEphemeralCompletionResult,
)


class HandlerRunnerEphemeralCompletion:
    """Split the awaited runners into finished and pending."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.COMPUTE_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.COMPUTE

    def handle(
        self, request: ModelRunnerEphemeralCompletionRequest
    ) -> ModelRunnerEphemeralCompletionResult:
        rows = (line.split() for line in request.container_lines)
        done = {
            row[0]
            for row in rows
            if len(row) == 4
            and row[1:3] == ["exited", "0"]
            and row[3].isdigit()
            and int(row[3]) > 0
        }
        return ModelRunnerEphemeralCompletionResult(
            finished=tuple(n for n in request.runner_names if n in done),
            pending=tuple(n for n in request.runner_names if n not in done),
        )
