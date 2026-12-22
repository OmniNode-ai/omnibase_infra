# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Node runtime for ``runner.ephemeral.completion``: the stand-up wait (OMN-28147).

Run as ``python -m omnibase_infra.nodes.node_deploy_runners.runtime_runner_ephemeral_completion``.
Prints each runner still awaited, one per line; the rest have finished.
"""

from __future__ import annotations

import argparse
import sys

from omnibase_infra.handlers.handler_runner_ephemeral_completion import (
    HandlerRunnerEphemeralCompletion,
)
from omnibase_infra.models.model_runner_ephemeral_completion_request import (
    ModelRunnerEphemeralCompletionRequest,
)


def main(argv: list[str] | None = None) -> int:
    """Exit 0 once answered; an unread host answers with every runner pending."""
    parser = argparse.ArgumentParser(
        description="Name the throwaway runners that have not finished a job."
    )
    parser.add_argument("--host", required=True)
    parser.add_argument("runner_names", nargs="+")
    args = parser.parse_args(argv)
    handler = HandlerRunnerEphemeralCompletion()
    result = handler.handle(
        ModelRunnerEphemeralCompletionRequest(
            host=args.host, runner_names=tuple(args.runner_names)
        )
    )
    if result.error_message:
        sys.stderr.write(f"[ephemeral-completion] unread: {result.error_message}\n")
    sys.stdout.write("".join(f"{name}\n" for name in result.pending))
    return 0


if __name__ == "__main__":
    sys.exit(main())
