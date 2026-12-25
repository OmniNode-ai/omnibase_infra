# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The uv cache limit reaches the job-start hook from the settings store (OMN-26893).

Runs the env prefix the installer builds for the h051 merge-queue pool in bash,
with a stand-in store reader where the deploy puts the real one, then runs the
real job-start hook with the real ``uv`` in that environment.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

_REPO = Path(__file__).resolve().parents[3]
_HOOK = _REPO / "docker" / "runners" / "runner-job-started.sh"
_COMPOSE = _REPO / "docker" / "docker-compose.runners-hp051-ci-mq-runner.yml"

pytestmark = [pytest.mark.integration]


def test_limit_from_the_store_bounds_the_cache(tmp_path: Path) -> None:
    policy = ModelRunnerLabHostTablePolicy()
    home = tmp_path / "home"
    reader = home / policy.store_reader_home_relative
    reader.parent.mkdir(parents=True)
    # Answers only for the limit, as the real reader does for a stored name.
    reader.write_text(
        "import sys\n"
        f'if sys.argv[-1] == "{policy.uv_cache_limit_setting}":\n'
        f'    print("export {policy.uv_cache_limit_setting}=3")\n'
    )
    cache = tmp_path / "uv-cache"
    payload = cache / "archive-v0" / "entry" / "payload"
    payload.parent.mkdir(parents=True)
    payload.write_bytes(os.urandom(6 * 1024 * 1024))
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "RUNNER_HOME": str(tmp_path / "actions-runner"),
        "RUNNER_NAME": "test-runner",
        "DISK_ADMISSION_DF_OVERRIDE_KB": str(50 * 1024 * 1024),
        "OMNI_GIT_MIRROR_DISABLE": "1",
        "OMNI_PYPI_CACHE_DISABLE": "1",
        "UV_CACHE_DIR": str(cache),
    }

    result = subprocess.run(
        [
            "bash",
            "-c",
            f'{policy.pool_env_prefix(_COMPOSE.read_text())} bash "$1"',
            "bash",
            str(_HOOK),
        ],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "limit 3 MB: uv cache prune" in result.stdout
    assert not payload.exists()
