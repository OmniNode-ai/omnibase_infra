# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28212: a declared mirror has to arrive on the host and be read by the runners.

The fleet config declared a mirror for every pool, and four things kept that from
being true on a running host: the deploy never copied the refresh script, the
refresh unit read no host value, a running runner was never moved onto the mirror
address, and a mirror with thousands of loose refs was too slow to answer the
job-start probe.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_infra.models.model_runner_config_drift_policy import (
    ModelRunnerConfigDriftPolicy,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNERS = REPO_ROOT / "docker" / "runners"
DEPLOY = REPO_ROOT / "scripts" / "deploy-runners.sh"
HOST_FILE_LINE = "EnvironmentFile=-/etc/default/omninode-git-mirror"


def _rsync_sources() -> str:
    """Every argument the real ``rsync_artifacts`` hands to rsync."""
    text = DEPLOY.read_text(encoding="utf-8")
    function = re.search(
        r"^rsync_artifacts\(\) \{.*?^\}", text, re.DOTALL | re.MULTILINE
    )
    assert function is not None
    harness = "\n".join(
        [
            "set -euo pipefail",
            "log() { :; }",
            "run_ssh() { :; }",
            "DRY_RUN=false",
            f'REPO_ROOT="{REPO_ROOT}"',
            f'RUNNER_FLEET_CONFIG="{REPO_ROOT}/config/runner_fleet.yaml"',
            "RUNNER_HOST=host RUNNER_HOST_DIR=/srv/runners",
            "rsync() { printf '%s\\n' \"$@\"; }",
            function.group(0),
            "rsync_artifacts",
        ]
    )
    result = subprocess.run(
        ["bash", "-c", harness], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize("name", ["git-mirror-refresh.sh", "git-mirror-repos.txt"])
def test_the_deploy_copies_the_mirror_refresh_to_the_host(name: str) -> None:
    assert str(RUNNERS / name) in _rsync_sources().splitlines()


def _refresh_units() -> list[Path]:
    fleet = yaml.safe_load((REPO_ROOT / "config" / "runner_fleet.yaml").read_text())
    return sorted(
        {
            REPO_ROOT / unit
            for row in fleet["hosts"]
            for unit in row.get("git_mirror", {}).get("units", [])
            if unit.endswith("git-mirror-refresh.service")
        }
    )


def test_every_declared_refresh_unit_reads_the_host_value() -> None:
    units = _refresh_units()

    assert units
    assert [u for u in units if HOST_FILE_LINE not in u.read_text().splitlines()] == []


def test_a_running_runner_without_the_mirror_address_is_drift() -> None:
    rendered = '{"volumes": [], "environment": {"OMNI_GIT_MIRROR_HOST": "host.docker.internal"}}'
    running = '{"mounts": [], "environment": {}}'

    drift = ModelRunnerConfigDriftPolicy.drift(rendered, running)

    assert drift == ("env:OMNI_GIT_MIRROR_HOST",)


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
