# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Node runtime for ``runner.ephemeral.completion``: the stand-up wait (OMN-28147).

Run as ``python -m omnibase_infra.nodes.node_deploy_runners.runtime_runner_ephemeral_completion``.
Reads ``<name> <status> <exit code> <finished-line count>`` lines on stdin and
prints each runner still awaited, one per line; the rest have finished.
"""

from __future__ import annotations

import argparse
import sys

from omnibase_infra.handlers.handler_runner_ephemeral_completion import (
    HandlerRunnerEphemeralCompletion,
)
from omnibase_infra.models.model_runner_container_observation import (
    ModelRunnerContainerObservation,
)
from omnibase_infra.models.model_runner_ephemeral_completion_request import (
    ModelRunnerEphemeralCompletionRequest,
)


def _observations(text: str) -> tuple[ModelRunnerContainerObservation, ...]:
    """A line of any other shape is a container that was not read."""
    rows = (line.split() for line in text.splitlines())
    return tuple(
        ModelRunnerContainerObservation(
            runner_name=row[0],
            status=row[1],
            exit_code=int(row[2]),
            finished_line_count=int(row[3]),
        )
        for row in rows
        if len(row) == 4 and row[2].isdigit() and row[3].isdigit()
    )


def main(argv: list[str] | None = None) -> int:
    """Exit 0 once answered; with nothing read, every runner is pending."""
    parser = argparse.ArgumentParser(
        description="Name the throwaway runners that have not finished a job."
    )
    parser.add_argument("runner_names", nargs="+")
    args = parser.parse_args(argv)
    handler = HandlerRunnerEphemeralCompletion()
    result = handler.handle(
        ModelRunnerEphemeralCompletionRequest(
            runner_names=tuple(args.runner_names),
            observations=_observations(sys.stdin.read()),
        )
    )
    sys.stdout.write("".join(f"{name}\n" for name in result.pending))
    return 0


if __name__ == "__main__":
    sys.exit(main())
