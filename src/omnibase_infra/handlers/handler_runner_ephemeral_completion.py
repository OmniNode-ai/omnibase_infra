# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Read which throwaway runners registered, took their job and exited 0 (OMN-28147).

GitHub deletes an ephemeral runner when its job ends, so the registry can never
read it ``online`` again. The evidence left is on the runner host: the container
exited 0 and its log holds the line the entrypoint prints only after it
registered and its listener ended on its own. A stop or a supervised kill also
exits without that line, so an exit code alone is not success.

The command line entry is
``nodes/node_deploy_runners/runtime_runner_ephemeral_completion.py``.
"""

from __future__ import annotations

import shlex
import subprocess

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_runner_ephemeral_completion_request import (
    ModelRunnerEphemeralCompletionRequest,
)
from omnibase_infra.models.model_runner_ephemeral_completion_result import (
    ModelRunnerEphemeralCompletionResult,
)

FINISHED_LOG_LINE = "[entrypoint] Ephemeral runner finished (exit 0)"


class HandlerRunnerEphemeralCompletion:
    """One SSH read per call, whatever the number of runners."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    def handle(
        self, request: ModelRunnerEphemeralCompletionRequest
    ) -> ModelRunnerEphemeralCompletionResult:
        names = " ".join(shlex.quote(name) for name in request.runner_names)
        script = (
            f"for n in {names}; do "
            "s=$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' \"$n\") "
            "|| continue; "
            '[ "$s" = "exited 0" ] || continue; '
            f'docker logs "$n" 2>&1 | grep -qF {shlex.quote(FINISHED_LOG_LINE)} '
            '&& echo "$n"; done; true'
        )
        try:
            done = subprocess.run(
                ["ssh", request.host, script],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
                timeout=request.ssh_timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return self._unread(request, type(exc).__name__)
        if done.returncode:
            return self._unread(request, f"ssh exited {done.returncode}")
        read = set(done.stdout.split())
        return ModelRunnerEphemeralCompletionResult(
            outcome="ok",
            finished=tuple(n for n in request.runner_names if n in read),
            pending=tuple(n for n in request.runner_names if n not in read),
        )

    @staticmethod
    def _unread(
        request: ModelRunnerEphemeralCompletionRequest, reason: str
    ) -> ModelRunnerEphemeralCompletionResult:
        return ModelRunnerEphemeralCompletionResult(
            outcome="error", pending=request.runner_names, error_message=reason
        )
