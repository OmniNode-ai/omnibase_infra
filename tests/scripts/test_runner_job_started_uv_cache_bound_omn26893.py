# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The pre-job hook keeps the runner's own uv cache under a declared limit (OMN-26893).

Nothing bounded a merge-queue runner's uv cache: it grew until jobs were killed for
memory and disks filled. Before a job runs nothing uses the runner's own cache, so
the hook measures ``UV_CACHE_DIR`` there and, past ``RUNNER_UV_CACHE_MAX_MB``, runs
``uv cache prune``; when the prune alone leaves it over the limit it empties the
cache. The limit comes from the settings store, never from the hook or the compose.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOK_SCRIPT = REPO_ROOT / "docker" / "runners" / "runner-job-started.sh"
MQ_COMPOSE = REPO_ROOT / "docker" / "docker-compose.runners-hp051-ci-mq-runner.yml"
DEPLOY_SCRIPT = REPO_ROOT / "scripts" / "deploy-runners.sh"
TEN_GB_KB = 10 * 5 * 1024 * 1024

pytestmark = [pytest.mark.unit]


def _fill(cache: Path, bucket: str, megabytes: int) -> None:
    entry = cache / bucket / "entry"
    entry.mkdir(parents=True)
    (entry / "payload").write_bytes(os.urandom(megabytes * 1024 * 1024))


def _size_mb(cache: Path) -> int:
    return sum(p.stat().st_size for p in cache.rglob("*") if p.is_file()) // (
        1024 * 1024
    )


def _run_hook(
    tmp_path: Path, cache: Path, limit_mb: str | None, path_prefix: Path | None = None
) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path / "user-home"),
        "RUNNER_HOME": str(tmp_path / "actions-runner"),
        "RUNNER_NAME": "test-runner",
        "DISK_ADMISSION_DF_OVERRIDE_KB": str(TEN_GB_KB),
        "OMNI_GIT_MIRROR_DISABLE": "1",
        "OMNI_PYPI_CACHE_DISABLE": "1",
        "UV_CACHE_DIR": str(cache),
    }
    if limit_mb is not None:
        env["RUNNER_UV_CACHE_MAX_MB"] = limit_mb
    if path_prefix is not None:
        env["PATH"] = f"{path_prefix}{os.pathsep}{env['PATH']}"
    return subprocess.run(
        ["bash", str(HOOK_SCRIPT)],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )


def test_cache_past_the_limit_is_pruned_below_it(tmp_path: Path) -> None:
    cache = tmp_path / "uv-cache"
    _fill(cache, "archive-v0", 6)
    assert _size_mb(cache) > 3

    result = _run_hook(tmp_path, cache, "3")

    assert result.returncode == 0, result.stdout + result.stderr
    assert _size_mb(cache) < 3
    assert "uv cache prune" in result.stdout


def test_cache_the_prune_cannot_shrink_is_emptied(tmp_path: Path) -> None:
    """A stub uv whose prune frees nothing: only the clean step gets it under."""
    cache = tmp_path / "uv-cache"
    _fill(cache, "git-v0", 6)
    stub = tmp_path / "stub-bin"
    stub.mkdir()
    (stub / "uv").write_text(
        '#!/bin/sh\necho "$2" >> "$(dirname "$0")/calls"\n'
        '[ "$2" = clean ] && rm -rf "$4"\nexit 0\n'
    )
    (stub / "uv").chmod(0o755)

    result = _run_hook(tmp_path, cache, "3", path_prefix=stub)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (stub / "calls").read_text().split() == ["prune", "clean"]
    assert not cache.exists() or _size_mb(cache) < 3


@pytest.mark.parametrize("limit_mb", ["100", None, ""])
def test_cache_under_the_limit_or_without_one_is_kept(
    tmp_path: Path, limit_mb: str | None
) -> None:
    cache = tmp_path / "uv-cache"
    _fill(cache, "archive-v0", 6)

    result = _run_hook(tmp_path, cache, limit_mb)

    assert result.returncode == 0, result.stdout + result.stderr
    assert _size_mb(cache) == 6
    assert "[runner-uv-cache]" not in result.stdout


def test_merge_queue_pool_takes_the_limit_from_the_settings_store() -> None:
    env = yaml.safe_load(MQ_COMPOSE.read_text())["x-runner-base"]["environment"]
    assert env["RUNNER_UV_CACHE_MAX_MB"] == "${RUNNER_UV_CACHE_MAX_MB:-}"
    policy = ModelRunnerLabHostTablePolicy()
    own_read = policy.store_read_fragment(("RUNNER_UV_CACHE_MAX_MB",))
    assert own_read in DEPLOY_SCRIPT.read_text()
    assert own_read in policy.pool_env_prefix(MQ_COMPOSE.read_text())
    # The reader is all or nothing: the limit never rides the shared settings read.
    assert "RUNNER_UV_CACHE_MAX_MB" not in policy.store_setting_names


def test_only_a_pool_with_a_cache_per_runner_declares_the_limit() -> None:
    """A hook on one runner cannot tell whether another is using a shared cache."""
    declaring = [
        path
        for path in sorted((REPO_ROOT / "docker").glob("docker-compose.runners*.yml"))
        if "RUNNER_UV_CACHE_MAX_MB:" in path.read_text()
    ]
    assert declaring == [MQ_COMPOSE]
    assert "shared-cache/uv" not in MQ_COMPOSE.read_text()
