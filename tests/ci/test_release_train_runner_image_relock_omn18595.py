# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A release bump must not reach the release PR with a stale runner image lock.

OMN-18595. The recorded release head moved pyproject.toml and uv.lock only, so
tests/ci/test_runner_image_identity.py failed on the release PR.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LOCK = "docker/runners/runner-image.lock.json"
_INPUTS = (
    "pyproject.toml",
    "uv.lock",
    ".github/actions/setup-python-uv/action.yml",
    "scripts/ci/ci_env_digest.py",
    "scripts/ci/ensure_ci_env.sh",
    "scripts/ci/post_release_dev_bump.py",
    "scripts/ci/runner_image_identity.py",
    _LOCK,
    "docker/docker-compose.runners-hp051-omnibase-ci-runner-ephemeral.yml",
)


def _verify(tree: Path) -> int:
    return subprocess.run(
        [sys.executable, "scripts/ci/runner_image_identity.py", "--mode", "verify"],
        cwd=tree,
        check=False,
        capture_output=True,
    ).returncode


@pytest.mark.live_contact(
    "tests/fixtures/omn18595/release_head_dabb990087_recording.json"
)
def test_the_cut_step_relocks_what_the_recorded_release_head_left_stale(
    tmp_path: Path, recorded_response: dict[str, Any]
) -> None:
    """Replay the recorded bump, then run the cut step's own relock block."""
    recorded_files = recorded_response["release_head_changed_files"]
    assert "uv.lock" in recorded_files
    assert _LOCK not in recorded_files
    for relative in _INPUTS:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((_REPO_ROOT / relative).read_bytes())
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    for argv in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "base"]):
        subprocess.run([*git, *argv], cwd=tmp_path, check=True)
    bump = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts/ci/release_train.py"),
            "bump-version",
            "--clone",
            str(tmp_path),
            "--version",
            "9.9.9",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    bumped = " ".join(bump.stdout.split())
    assert _verify(tmp_path) != 0, "control: a bump alone leaves the lock stale"

    workflow = (
        _REPO_ROOT / ".github" / "workflows" / "release-train-nightly.yml"
    ).read_text(encoding="utf-8")
    assert "# >>> runner-image-relock" in workflow, "the cut step never relocks"
    block = workflow.split("# >>> runner-image-relock", 1)[1]
    block = block.split("# <<< runner-image-relock", 1)[0]
    done = subprocess.run(
        [
            "bash",
            "-c",
            f"set -euo pipefail\nstaged=({bumped})\n{block}\n"
            "printf '%s\\n' \"${staged[@]}\"\n",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )

    assert _LOCK in done.stdout.splitlines()
    assert _verify(tmp_path) == 0
