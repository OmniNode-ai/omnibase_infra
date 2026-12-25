# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28212: the shipped mirror refresh, run for real against a local upstream, leaves a mirror with no loose refs."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

RUNNERS = Path(__file__).resolve().parents[3] / "docker" / "runners"


@pytest.mark.skipif(shutil.which("flock") is None, reason="the refresh takes a flock")
def test_a_refresh_leaves_no_loose_refs(tmp_path: Path) -> None:
    """Thousands of loose ref files made one ref listing take 103 s on a runner host."""
    upstream = tmp_path / "upstream" / "example.git"
    # Scrubbed: a hook's GIT_DIR would point these git calls at the invoking worktree.
    env = scrub_git_location_env(os.environ)
    env.update(
        {
            "HOME": str(tmp_path),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.{upstream.parent}/.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://github.com/example-org/",
            "OMNI_GIT_MIRROR_ROOT": str(tmp_path / "mirrors"),
            "OMNI_GIT_MIRROR_ORG": "example-org",
        }
    )

    # The script stamps its journal with GNU ``date -Is``; the stamp is not under test.
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "date").write_text("#!/bin/sh\necho now\n", encoding="utf-8")
    (shim / "date").chmod(0o755)
    env["PATH"] = f"{shim}{os.pathsep}{env['PATH']}"

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            env=scrub_git_location_env(env),
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    source = tmp_path / "source"
    git("init", "-q", str(source))
    git("-C", str(source), "commit", "-q", "--allow-empty", "-m", "one")
    git("clone", "-q", "--bare", str(source), str(upstream))
    for number in range(3):
        git("-C", str(upstream), "branch", f"topic/{number}")
    script_dir = tmp_path / "script"
    script_dir.mkdir()
    script = Path(shutil.copy(RUNNERS / "git-mirror-refresh.sh", script_dir))
    (script_dir / "git-mirror-repos.txt").write_text("example\n", encoding="utf-8")
    mirror = tmp_path / "mirrors" / "example.git"

    def refresh() -> None:
        result = subprocess.run(
            ["bash", str(script)], env=env, capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stdout + result.stderr

    refresh()
    git("-C", str(upstream), "branch", "topic/later")
    refresh()

    assert [p for p in (mirror / "refs").rglob("*") if p.is_file()] == []
    assert "refs/heads/topic/later" in git("-C", str(mirror), "for-each-ref")
