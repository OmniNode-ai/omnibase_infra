# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A build directory with no sibling overlay clone provisions it from the settings store value (OMN-26724).

THE RECORD: 2026-12-16 06:18Z to 13:12Z, 12 dev builds failed at step overlay-archive with
FileNotFoundError on a clone the moved build directory no longer had beside it. Every value
here is synthetic.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from deploy_agent import agent as agent_mod
from deploy_agent import executor as executor_mod
from deploy_agent.lab_overlay import LabOverlayApplier, LabOverlayRefusalError

pytestmark = pytest.mark.unit


def _git(repo: Path, *args: str, check: bool = True) -> str:
    """Run a git command inside *repo* and return stripped stdout."""
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=check,
    )
    return result.stdout.strip()


def _init_repo(path: Path) -> None:
    """Initialise a bare-less repo with an initial commit on branch *dev*."""
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init")
    _git(path, "checkout", "-b", "dev")
    _git(path, "config", "user.email", "test@test.local")
    _git(path, "config", "user.name", "Test")
    # Seed commit so the branch exists
    (path / ".keep").write_text("")
    _git(path, "add", ".keep")
    _git(path, "commit", "-m", "init")


def _commit_file(repo: Path, rel_path: str, content: str, message: str) -> str:
    """Write *rel_path*, stage, commit, and return the resulting sha."""
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    _git(repo, "add", rel_path)
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def lane_store() -> Any:
    return executor_mod.load_dev_boot_guard("handlers.util_runtime_lane_store")


def _canonical(tmp_path: Path) -> Path:
    canonical = tmp_path / "canonical_src"
    _init_repo(canonical)
    _commit_file(canonical, "k8s/x.txt", "hello", "add x")
    return canonical


def _source(lane_store: Any, build_dir: Path, origin: str | None) -> Any:
    environ = {lane_store.OVERLAY_SOURCE_NAME: origin} if origin else {}
    return lane_store.overlay_source(executor_mod, environ, str(build_dir))


def test_a_build_dir_with_no_sibling_clone_provisions_it_and_archives(
    tmp_path: Path, lane_store: Any
) -> None:
    canonical = _canonical(tmp_path)
    build_dir = tmp_path / "build" / "app"
    build_dir.mkdir(parents=True)
    source = _source(lane_store, build_dir, str(canonical))
    assert source.directory == tmp_path / "build" / "canonical_src"
    assert not source.directory.exists()

    source.ensure()

    out = tmp_path / "out"
    applier = LabOverlayApplier(
        state_dir=tmp_path / "state",
        repo_dir=build_dir,
        overlay_source_dir=source.directory,
        env=os.environ,
    )
    assert applier.archive_overlay(out) == _git(canonical, "rev-parse", "dev")
    assert (out / "k8s" / "x.txt").read_text() == "hello"


def test_an_absent_clone_with_no_store_value_refuses_by_the_settings_name(
    tmp_path: Path, lane_store: Any
) -> None:
    source = _source(lane_store, tmp_path / "app", None)
    with pytest.raises(FileNotFoundError, match="DEPLOY_AGENT_LAB_OVERLAY_SOURCE"):
        source.ensure()
    assert not source.directory.exists()


def test_an_existing_clone_is_not_recloned(tmp_path: Path, lane_store: Any) -> None:
    canonical = _canonical(tmp_path)
    clone = tmp_path / "build" / "canonical_src"
    clone.parent.mkdir()
    subprocess.run(["git", "clone", "--quiet", str(canonical), str(clone)], check=True)
    before = (clone / ".git").stat().st_ino
    # An origin that cannot be cloned proves no clone is attempted.
    source = lane_store.OverlaySource("/nonexistent/origin", clone, 30.0)
    source.ensure()
    assert (clone / ".git").stat().st_ino == before


def test_a_failed_clone_refuses_instead_of_leaving_a_missing_directory(
    tmp_path: Path, lane_store: Any
) -> None:
    source = lane_store.OverlaySource(
        str(tmp_path / "no_such_origin"), tmp_path / "build" / "gone", 30.0
    )
    with pytest.raises(subprocess.CalledProcessError):
        source.ensure()


def test_the_store_value_wins_over_the_environment_and_names_the_sibling(
    monkeypatch: pytest.MonkeyPatch, lane_store: Any
) -> None:
    stored = {lane_store.OVERLAY_SOURCE_NAME: "/synthetic/home/overlay_src"}
    monkeypatch.setattr(lane_store, "deploy_store_settings", lambda _x, _e: stored)
    environ = {lane_store.OVERLAY_SOURCE_NAME: "/env/other"}
    source = lane_store.overlay_source(executor_mod, environ, agent_mod.REPO_DIR)
    assert source.origin == "/synthetic/home/overlay_src"
    assert source.directory == Path(agent_mod.REPO_DIR).parent / "overlay_src"
