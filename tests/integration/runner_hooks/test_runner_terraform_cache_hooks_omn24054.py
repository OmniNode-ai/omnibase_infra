# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A pool's job hooks run over two runner homes and one shared terraform plugin cache (OMN-24054).

The job-start hook is the script the pool mounts and the job-completed hook is the text a pool's compose file
carries. Both run in bash over a runner directory layout, with the cache reached through each runner's tool cache
link as a CI job reaches it.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
import time
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[3]
_STARTED = _REPO / "docker" / "runners" / "runner-job-started.sh"
_COMPOSE = _REPO / "docker" / "docker-compose.runners-hp053-ci-runner.yml"

pytestmark = [pytest.mark.integration]


class _Runner:
    def __init__(self, root: Path, name: str, shared: Path, hook: Path) -> None:
        home = root / name / "home"
        self.runner_home = home / "actions-runner"
        self.work = self.runner_home / "_work"
        self.cache_link = self.work / "_tool" / "terraform-plugin-cache"
        self.hook = hook
        (self.work / "_tool").mkdir(parents=True)
        (self.runner_home / "_diag").mkdir()
        (home / ".cache").mkdir()
        (home / ".cache" / "terraform-plugins").symlink_to(shared)
        event = root / name / "event.json"
        event.write_text('{"repository": {"private": true}}', encoding="utf-8")
        self.env = {
            "PATH": os.environ["PATH"],
            "HOME": str(home),
            "RUNNER_HOME": str(self.runner_home),
            "RUNNER_NAME": name,
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_WORKSPACE": str(self.work / "repo" / "repo"),
            "DISK_ADMISSION_DF_OVERRIDE_KB": str(50 * 1024 * 1024),
            "OMNI_GIT_MIRROR_DISABLE": "1",
            "OMNI_PYPI_CACHE_DISABLE": "1",
            "RUNNER_DIAG_LOG_MAX_AGE_DAYS": "3",
            "RUNNER_TERRAFORM_PLUGIN_CACHE_MAX_MB": "3",
        }

    def start_job(self) -> None:
        self._run(_STARTED)

    def complete_job(self) -> str:
        return self._run(self.hook)

    def _run(self, script: Path) -> str:
        result = subprocess.run(
            ["bash", str(script)],
            env=self.env,
            cwd=self.runner_home,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout


@pytest.fixture
def pool(tmp_path: Path) -> tuple[_Runner, _Runner, Path]:
    document = yaml.safe_load(_COMPOSE.read_text(encoding="utf-8"))
    content = document.get("configs", {}).get("runner-job-completed", {})
    hook = tmp_path / "runner-job-completed.sh"
    hook.write_text(str(content.get("content", "")).replace("$$", "$"))
    shared = tmp_path / "shared-cache"
    shared.mkdir()
    return (
        _Runner(tmp_path, "runner-1", shared, hook),
        _Runner(tmp_path, "runner-2", shared, hook),
        shared,
    )


def _provider(shared: Path, version: str, age_days: int) -> Path:
    folder = shared / "registry.terraform.io/hashicorp/aws" / version / "linux_amd64"
    folder.mkdir(parents=True)
    (folder / "terraform-provider-aws").write_bytes(os.urandom(2 * 1024 * 1024))
    stamp = time.time() - age_days * 86400
    os.utime(folder, (stamp, stamp))
    return folder


def test_a_job_leaves_no_checkout_or_old_log_and_links_the_shared_cache(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    runner, _, shared = pool
    old_log = runner.runner_home / "_diag" / "Worker_old.log"
    old_log.write_text("x")
    os.utime(old_log, (0, 0))

    runner.start_job()
    checkout = runner.work / "repo" / "repo"
    sibling = runner.work / "sibling"
    checkout.mkdir(parents=True, exist_ok=True)
    (checkout / "build.log").write_text("x")
    sibling.mkdir()
    runner.complete_job()

    assert not checkout.exists()
    assert not sibling.exists()
    assert not old_log.exists()
    assert runner.cache_link.resolve() == shared.resolve()


def test_the_trim_waits_for_a_shared_lock_taken_through_another_runners_link(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    """What a `terraform init` step holding `flock -s` on its own `$TF_PLUGIN_CACHE_DIR/.lock` gets."""
    first, second, shared = pool
    first.complete_job()
    old = _provider(shared, "5.0.0", age_days=30)
    new = _provider(shared, "5.1.0", age_days=1)

    with (first.cache_link / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        held_log = second.complete_job()
        assert old.is_dir()
        assert new.is_dir()
        assert "locked by another runner" in held_log

    second.complete_job()

    assert not old.exists()
    assert new.is_dir()
