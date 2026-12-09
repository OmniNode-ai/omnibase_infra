# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: ``refresh_clone`` moves a real git clone onto its origin's main.

Runs the real ``git`` against a local origin and a clone of it, with the node contract's own
``overlay_revision_render`` block as the declaration: a clone behind main reaches the tip, and a
clone that holds a commit of its own is left where it is.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_overlay_revision as revision,
)

pytestmark = pytest.mark.integration

_CONTRACT = Path(revision.__file__).with_name("contract.yaml")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env={**scrub_git_location_env(os.environ), "GIT_TERMINAL_PROMPT": "0"},
    ).stdout.strip()


def _commit(repo: Path, name: str, text: str) -> str:
    (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", f"edit {name}")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def declared() -> dict[str, object]:
    config = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))["config"]
    block: dict[str, object] = dict(config["overlay_revision_render"])
    return block


@pytest.fixture
def stores(tmp_path: Path) -> tuple[Path, Path]:
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    _git(origin, "config", "user.email", "t@t.t")
    _git(origin, "config", "user.name", "t")
    _commit(origin, "a.yaml", "a: 1\n")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    _git(clone, "config", "user.email", "t@t.t")
    _git(clone, "config", "user.name", "t")
    return origin, clone


def test_a_clone_behind_main_is_fast_forwarded_to_the_tip(
    declared: dict[str, object], stores: tuple[Path, Path], tmp_path: Path
) -> None:
    origin, clone = stores
    tip = _commit(origin, "a.yaml", "a: 2\n")

    revision.refresh_clone(
        declared, tmp_path / "state", {str(declared["clone_env"]): str(clone)}
    )

    assert _git(clone, "rev-parse", "HEAD") == tip
    assert (clone / "a.yaml").read_text(encoding="utf-8") == "a: 2\n"


def test_a_clone_holding_a_commit_of_its_own_is_never_reset(
    declared: dict[str, object], stores: tuple[Path, Path], tmp_path: Path
) -> None:
    origin, clone = stores
    own = _commit(clone, "own.yaml", "b: 1\n")
    _commit(origin, "a.yaml", "a: 2\n")

    revision.refresh_clone(
        declared, tmp_path / "state", {str(declared["clone_env"]): str(clone)}
    )

    assert _git(clone, "rev-parse", "HEAD") == own
