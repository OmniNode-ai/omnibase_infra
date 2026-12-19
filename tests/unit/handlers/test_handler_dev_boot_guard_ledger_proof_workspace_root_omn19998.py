# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The post-roll ledger proof binds the workspace root, not its build worktree's parent (OMN-19998).

Dev job 251d9328 (2026-12-01T03:15Z, omni-201) failed its boot step with
``work ledger: ledger exited 2`` and the guard restored the previous image. Since
OMN-26724 the agent builds in ``<root>/deploy-build/omnibase_infra``; ``scripts/onex``
derives its workspace from its own location, so the proof read ``<root>/deploy-build``,
found no dispatch venv there, named a reconcile of that directory and refused with
exit 2. ``OMNIBASE_PATH`` is the wrapper's own override of that derivation.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import types
from pathlib import Path

import pytest

from omnibase_infra.handlers import handler_dev_boot_guard as guard

pytestmark = pytest.mark.unit

READER_TAIL = "__i.runtime-main.__t.onex.cmd.omnimarket.work-ledger-query-requested.v1"

REPO_ROOT = Path(__file__).resolve().parents[3]

# The tail the failed job recorded (job 251d9328, errors[0]); no secret in it.
_RECORDED_REFUSAL = (
    "[onex] reconcile: bash /data/omninode/deploy-build/omnibase_infra/scripts/"
    "reconcile-workspace-venvs.sh --omni-home /data/omninode/deploy-build;"
)


def _execution(tmp_path: Path, seen: list[list[str]]) -> types.SimpleNamespace:
    build = tmp_path / "deploy-build" / "omnibase_infra"
    contract = build / guard.WORK_LEDGER_CONTRACT
    contract.parent.mkdir(parents=True)
    contract.write_text(
        (REPO_ROOT / guard.WORK_LEDGER_CONTRACT).read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    def run(
        command: list[str], timeout: int, *, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        if command[0] != "env":  # a readiness probe (OMN-27233), not the proof
            return subprocess.CompletedProcess(
                command, 0, "work_ledger_query_effect.consume. " + READER_TAIL, ""
            )
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")

    return types.SimpleNamespace(
        REPO_DIR=str(build),
        WORKSPACE_ROOT=str(tmp_path),
        _run=run,
        subprocess=subprocess,
    )


def test_proof_names_the_workspace_root_for_the_wrapper(tmp_path: Path) -> None:
    seen: list[list[str]] = []
    guard._prove_work_ledger_answers(_execution(tmp_path, seen))
    (command,) = seen
    entry = command.index(f"{tmp_path}/deploy-build/omnibase_infra/scripts/onex")
    assert f"OMNIBASE_PATH={tmp_path}" in command[:entry]
    assert command[0] == "env"


def test_wrapper_from_the_build_worktree_refuses_without_the_root(
    tmp_path: Path,
) -> None:
    """Known bad: the wrapper, run as the agent ran it, derives deploy-build and exits 2."""
    scripts = tmp_path / "deploy-build" / "omnibase_infra" / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy(REPO_ROOT / "scripts" / "onex", scripts / "onex")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ONEX_")}
    env.pop("OMNIBASE_PATH", None)
    done = subprocess.run(
        [str(scripts / "onex"), "ledger", "query"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert done.returncode == 2
    assert f"--omni-home {tmp_path}/deploy-build" in done.stderr
    assert "--omni-home /data/omninode/deploy-build" in _RECORDED_REFUSAL
