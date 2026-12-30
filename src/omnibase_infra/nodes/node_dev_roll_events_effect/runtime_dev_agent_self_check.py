# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy agent's one-shot self-check of a candidate code ref (OMN-26494).

Run as ``python <this file>`` by ``runtime_dev_agent_adoption.adopts`` with the candidate clone
on ``PYTHONPATH``: it builds the candidate's ``DeployAgent`` and runs every tick of the poll
loop's idle branch once each (``TICKS``): the self-update check, the branch-install re-apply, the
idle converge (with the idle restore it calls, run first), the post-failure converge and the
forward-migration converge. They run against a fake clock and a dry run: no Docker, no git, no
Kafka publish, no host command and no ledger append. The recreate window gate in front of a tick
is the real one from the candidate's policy with a recorder in place of its announcement
publisher, so a tick that asks it with a request the window model refuses raises here as it
raised on the dev host (omnibase_infra#6080). The load gate is read and then answers open, so a
loaded host does not stop a tick short of the window.

``_job_reading`` (the pin check) is the one idle step that is not run: it logs every exception
itself, so it cannot stop the agent.

Exit 0 when no tick raised; exit 1 and one line per raised tick on stderr otherwise. The
agent's own seams stand in for what a tick reads (the runtime's presence, the followed refs,
the dev tags, the migration fingerprint) and for the step that does its work; the converge and
post-failure decisions are fixed to CONVERGE, so the tick body that asks the gate runs whatever
the host's records say. The verdict rules themselves are pure and have their own tests; what
this runs is the code that wires them to the window and to the job path.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from omnibase_infra.models.model_dev_agent_self_check_result import (
        ModelDevAgentSelfCheckResult,
    )

logger = logging.getLogger(__name__)

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
#: The handler and its models, loaded from this checkout: the agent's installed package is
#: an older release than the candidate under check.
_MODULES = (
    "models/model_dev_agent_self_check_request.py",
    "models/model_dev_agent_self_check_result.py",
    "handlers/handler_dev_agent_self_check.py",
)


def _load(relative: str) -> ModuleType:
    name = "omnibase_infra." + relative.removesuffix(".py").replace("/", ".")
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _PACKAGE_ROOT / relative)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load the self-check: {relative}")
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_request, _, _handler = (_load(relative) for relative in _MODULES)
TICKS = _handler.TICKS
#: This file is the check's entry point, so it holds the one handler instance.
_SELF_CHECK = _handler.HandlerDevAgentSelfCheck()


def run_self_check(agent: object, repo_root: Path) -> ModelDevAgentSelfCheckResult:
    """``HandlerDevAgentSelfCheck`` on ``agent`` and the checkout at ``repo_root``."""
    request = _request.ModelDevAgentSelfCheckRequest(agent=agent, repo_root=repo_root)
    result: ModelDevAgentSelfCheckResult = _SELF_CHECK.handle(request)
    return result


def main() -> int:
    """Build the candidate's agent in a scratch state directory and run the check."""
    scratch = tempfile.mkdtemp(prefix="deploy-agent-self-check-")
    for name in ("ONEX_LEDGER_BUS_APPEND_COMMAND",):
        os.environ.pop(name, None)
    from deploy_agent import agent as agent_mod

    root = Path(__file__).resolve().parents[4]
    with _handler._swapped(agent_mod, "STATE_DIR", Path(scratch) / "jobs"):
        agent = agent_mod.DeployAgent(skip_self_update=True)
    try:
        report = run_self_check(agent, root)
    finally:
        for pool in ("_job_pool", "_lag_pool", "_settle_pool"):
            getattr(agent, pool).shutdown(wait=False)
    failures = report.failures
    for name, trace in failures.items():
        sys.stderr.write(f"self-check: tick {name} raised\n{trace}\n")
    sys.stdout.write(
        f"self-check: {len(TICKS) - len(failures)} of {len(TICKS)} idle ticks ran clean\n"
    )
    return report.exit_code


if __name__ == "__main__":
    sys.exit(main())
