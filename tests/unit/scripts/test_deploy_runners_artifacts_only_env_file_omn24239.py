# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: ``deploy-runners.sh --artifacts-only --host`` runs the host-settings convergence, token-free.

Operator rulings 2026-12-08T13:10:12Z and 13:15:15Z: a host keeps only its bootstrap file. The installer removes a runner
host's ``docker/.env`` once the settings store serves every name left in it, but only inside the stand-up and relabel
modes (which read or mint registration tokens and recreate containers). A host whose pool is not rolled kept the file and
the host drift check reported ``env-file-placed:host-env``. ``--artifacts-only`` now runs the same preparation effect on a
``--host`` host.

Seams held here: the shell branch against the effect it calls (the file goes only through the policy's converge, run
under the modeled host of the tmp-dir tests), and the branch text of ``main`` in the script.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit.scripts.test_deploy_runners_tmp_dirs_omn19998 import (
    SCRIPT,
    deploy,
)
from tests.unit.scripts.test_deploy_runners_tmp_dirs_omn19998 import (
    host as _host_fixture,
)

pytestmark = pytest.mark.unit

host = (
    _host_fixture  # the sibling file's modeled-host fixture, registered in this module
)

READER = ".omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py"
ENV_FILE = ".omnibase/runners/docker/.env"
HELD = "RUNNER_LAB_HOST_TABLE=/x\nGITHUB_ORG_URL=a\nUV_HTTP_TIMEOUT=300\n"
STORE_ANSWERS = "import sys\nsys.exit(0)\n"
STORE_REFUSES = "import sys\nsys.exit(1)\n"


@pytest.fixture(autouse=True)
def _no_clone_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """The node's action-archive cache fill reads ``OMNI_HOME`` as its clone root and fetches from GitHub.

    The dod-verify runner sets it, so without this the test waited on the network and hit the 120 s subprocess limit
    (head 67eb6b8f0). The fill is not the seam under test; with no clone root the node skips it.
    """
    monkeypatch.delenv("OMNI_HOME", raising=False)


def _arrange(host, *, reader: str | None, env_text: str = HELD) -> Path:
    _, state, _ = host
    home = state.parent
    env_file = home / ENV_FILE
    env_file.write_text(env_text, encoding="utf-8")
    if reader is not None:
        path = home / READER
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(reader, encoding="utf-8")
    return env_file


def test_artifacts_only_removes_the_env_file_the_store_serves(host) -> None:
    env_file = _arrange(host, reader=STORE_ANSWERS)
    result = deploy(host, "--artifacts-only")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not env_file.exists()


def test_artifacts_only_leaves_the_file_when_the_store_does_not_answer(host) -> None:
    """Control: the removal comes from the converge's store answer, not from the harness."""
    env_file = _arrange(host, reader=STORE_REFUSES)
    result = deploy(host, "--artifacts-only")
    assert result.returncode == 0, result.stdout + result.stderr
    assert env_file.read_text(encoding="utf-8") == (
        "GITHUB_ORG_URL=a\nUV_HTTP_TIMEOUT=300\n"
    )


def test_artifacts_only_leaves_a_file_holding_an_unserved_line(host) -> None:
    env_file = _arrange(
        host, reader=STORE_ANSWERS, env_text=HELD + "SOME_HAND_PLACED_VALUE=1\n"
    )
    result = deploy(host, "--artifacts-only")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SOME_HAND_PLACED_VALUE=1\n" in env_file.read_text(encoding="utf-8")


def test_artifacts_only_dry_run_touches_nothing(host) -> None:
    env_file = _arrange(host, reader=STORE_ANSWERS)
    _, _, calls = host
    result = deploy(host, "--artifacts-only", "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert env_file.read_text(encoding="utf-8") == HELD
    assert not calls.exists()


def test_artifacts_only_removes_the_primary_hosts_env_file(host) -> None:
    """Drift cause host-drift:h201:env-file-placed:host-env: no installer path converged the primary host's file."""
    env_file = _arrange(
        host, reader=STORE_ANSWERS, env_text="RUNNER_TOKEN=stale\n" + HELD
    )
    result = deploy(host, "--artifacts-only", host_flags=())
    assert result.returncode == 0, result.stdout + result.stderr
    assert not env_file.exists()


def test_artifacts_only_leaves_the_primary_hosts_file_when_the_store_does_not_answer(
    host,
) -> None:
    env_file = _arrange(host, reader=STORE_REFUSES)
    result = deploy(host, "--artifacts-only", host_flags=())
    assert result.returncode == 0, result.stdout + result.stderr
    assert env_file.read_text(encoding="utf-8") == (
        "GITHUB_ORG_URL=a\nUV_HTTP_TIMEOUT=300\n"
    )


def test_artifacts_only_dry_run_touches_nothing_on_the_primary_host(host) -> None:
    env_file = _arrange(host, reader=STORE_ANSWERS)
    result = deploy(host, "--artifacts-only", "--dry-run", host_flags=())
    assert result.returncode == 0, result.stdout + result.stderr
    assert env_file.read_text(encoding="utf-8") == HELD


def test_the_script_branch_calls_the_preparation_on_every_host() -> None:
    """The seam with the script: this fails when the branch loses the call or puts a host guard back on it."""
    lines = [
        line
        for line in SCRIPT.read_text(encoding="utf-8").splitlines()
        if line.lstrip().startswith('if "${ARTIFACTS_ONLY}"; then')
    ]
    assert len(lines) == 1, "main has no single-line --artifacts-only branch"
    branch = lines[0]
    assert "rsync_artifacts; ensure_runner_tmp_dirs; return 0; fi" in branch
    assert "SECONDARY_HOST" not in branch
