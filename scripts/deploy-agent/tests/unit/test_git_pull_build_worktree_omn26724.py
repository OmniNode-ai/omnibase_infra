# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A build stages in its own worktree and never moves the canonical clone (OMN-26724).

Measured on h201 2026-11-30: the canonical omnibase_infra clone's dev reflog showed
a reset to a lane branch tip at :00:07 of three consecutive hours. ``git_pull``
runs ``reset --hard <git_ref>`` in ``REPO_DIR``, which the dev unit left at its
default, the canonical clone, so a registered branch install moved the shared
clone's branch off ``dev``. The dev unit now declares ``DEPLOY_AGENT_REPO_DIR`` as
a worktree that its ExecStartPre cuts from the deploy-source clone.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
from deploy_agent import executor as executor_mod
from deploy_agent.events import EnumRuntimeLane, Phase, PhaseStatus
from deploy_agent.executor import DeployExecutor

pytestmark = pytest.mark.unit

_DEV_UNIT = Path(__file__).resolve().parents[2] / "deploy" / "deploy-agent-dev.service"
_LANES_DIR = "omni" + "_home"
_UNIT_BUILD = "/data/omninode/deploy-build/omnibase_infra"
_UNIT_SOURCE = "/data/omninode/omnibase_infra"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.email=t@t", "-c", "user.name=t", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _noop(phase: Phase, status: PhaseStatus) -> None:
    pass


def _provision_command(build: Path, source: Path) -> str:
    """The unit's ExecStartPre that cuts the build worktree, re-pointed at tmp paths."""
    prefix = "ExecStartPre=/bin/sh -c "
    lines = [
        line
        for line in _DEV_UNIT.read_text().splitlines()
        if line.startswith(prefix) and "worktree add" in line
    ]
    assert len(lines) == 1, lines
    command = lines[0].removeprefix(prefix).strip("'").replace("$$", "$")
    return command.replace(_UNIT_BUILD, str(build)).replace(_UNIT_SOURCE, str(source))


@pytest.fixture
def clones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    origin = tmp_path / "origin.git"
    subprocess.run(
        ["git", "init", "-q", "--bare", "-b", "dev", str(origin)], check=True
    )
    canonical = tmp_path / "source" / "omnibase_infra"
    canonical.parent.mkdir()
    subprocess.run(["git", "clone", "-q", str(origin), str(canonical)], check=True)
    (canonical / "f.txt").write_text("dev\n")
    _git(canonical, "add", "f.txt")
    _git(canonical, "commit", "-qm", "dev tip")
    _git(canonical, "push", "-q", "origin", "dev")
    _git(canonical, "checkout", "-qb", "omn-lane")
    (canonical / "f.txt").write_text("lane\n")
    _git(canonical, "commit", "-qam", "lane tip")
    _git(canonical, "push", "-q", "origin", "omn-lane")
    _git(canonical, "checkout", "-q", "dev")
    monkeypatch.setattr(executor_mod, "assert_ref_not_stale_branch", lambda facts: None)
    monkeypatch.setenv("OMNI_HOME", str(tmp_path))
    return {
        "canonical": canonical,
        "build": tmp_path / "deploy-build" / "omnibase_infra",
    }


def test_branch_ref_resets_only_the_provisioned_build_worktree(
    clones: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    canonical, build = clones["canonical"], clones["build"]
    monkeypatch.setattr(executor_mod, "REPO_DIR", str(build))
    dev_before = _git(canonical, "rev-parse", "HEAD")
    command = _provision_command(build, canonical)
    subprocess.run(["/bin/sh", "-c", command], check=True)
    # Idempotent: the next start keeps the worktree it already has.
    subprocess.run(["/bin/sh", "-c", command], check=True)
    sha = DeployExecutor().git_pull(
        "origin/omn-lane", lane=EnumRuntimeLane.DEV, on_phase_update=_noop
    )
    assert sha == _git(canonical, "rev-parse", "origin/omn-lane")
    assert _git(build, "rev-parse", "HEAD") == sha
    assert _git(canonical, "rev-parse", "HEAD") == dev_before
    assert _git(canonical, "symbolic-ref", "--short", "HEAD") == "dev"
    assert (canonical / "f.txt").read_text() == "dev\n"


def test_positive_control_a_build_dir_that_is_the_clone_moves_it(
    clones: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The measured defect: REPO_DIR left at the clone resets the clone's files."""
    canonical = clones["canonical"]
    monkeypatch.setattr(executor_mod, "REPO_DIR", str(canonical))
    DeployExecutor().git_pull(
        "origin/omn-lane", lane=EnumRuntimeLane.DEV, on_phase_update=_noop
    )
    assert (canonical / "f.txt").read_text() == "lane\n"


def test_dev_unit_declares_the_build_worktree_apart_from_the_canonical_clone() -> None:
    text = _DEV_UNIT.read_text()
    env = dict(re.findall(r'^Environment="?(\w+)=(\S*?)"?$', text, re.M))
    assert env["DEPLOY_AGENT_REPO_DIR"] == _UNIT_BUILD
    assert _LANES_DIR not in env["DEPLOY_AGENT_REPO_DIR"]
    assert env["DEPLOY_AGENT_REPO_DIR"] != _UNIT_SOURCE
    protected = re.search(r'DEPLOY_AGENT_ENV_PROTECTED=([^"]*)"', text)
    assert protected
    assert "DEPLOY_AGENT_REPO_DIR" in protected.group(1).split()
