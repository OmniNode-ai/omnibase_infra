# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The overlay source provisions a missing sibling clone from a real git origin (OMN-26724)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_infra.handlers.util_runtime_lane_store import OverlaySource

pytestmark = pytest.mark.integration


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        env=scrub_git_location_env(),
    )


def test_ensure_clones_a_real_origin_once(tmp_path: Path) -> None:
    origin = tmp_path / "origin_src"
    origin.mkdir()
    _git(origin, "init")
    _git(origin, "config", "user.email", "t@test.local")
    _git(origin, "config", "user.name", "T")
    (origin / "f.txt").write_text("x")
    _git(origin, "add", "f.txt")
    _git(origin, "commit", "-m", "init")
    clone = tmp_path / "build" / "origin_src"

    source = OverlaySource(str(origin), clone, 60.0)
    source.ensure()

    assert (clone / ".git").exists()
    assert (clone / "f.txt").read_text() == "x"
    # An origin that no longer exists proves a present clone is not recloned.
    OverlaySource(str(tmp_path / "gone"), clone, 60.0).ensure()
