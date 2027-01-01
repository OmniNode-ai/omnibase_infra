# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Command line entry ``deploy-runners.sh`` asks for a host's runner count (OMN-26093).

Run as ``python -m omnibase_infra.nodes.node_deploy_runners.runtime_runner_jobs_at_once FLEET_CONFIG HOST [POOL]``.
It prints ``<declared> <count>``; a refusal prints its reason to stderr and exits 1.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from omnibase_infra.handlers.handler_runner_jobs_at_once import HandlerRunnerJobsAtOnce
from omnibase_infra.models.model_runner_jobs_at_once_request import (
    ModelRunnerJobsAtOnceRequest,
)


def main(argv: Sequence[str]) -> int:
    fleet_config, host, *pool = argv
    request = ModelRunnerJobsAtOnceRequest(
        fleet_config=Path(fleet_config), host=host, pool="".join(pool)
    )
    try:
        handler = HandlerRunnerJobsAtOnce()
        result = asyncio.run(handler.handle(request))
    except ValueError as exc:
        sys.stderr.write(f"[deploy-runners] ERROR: {exc}\n")
        return 1
    sys.stdout.write(f"{result.declared} {result.count}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
