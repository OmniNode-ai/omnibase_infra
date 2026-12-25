# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28045: Docker Compose renders each pool's memory from the contract default, or from the store's value."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)
from omnibase_infra.models.model_runner_memory_policy import ModelRunnerMemoryPolicy

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
POOLS = ("hp051-ci-runner", "hp051-omnibase-ci-runner", "hp053-ci-runner")
GIB = 1 << 30


def _rendered_limits(pool: str, home: Path, store_value: str | None) -> set[int]:
    compose = REPO_ROOT / "docker" / f"docker-compose.runners-{pool}.yml"
    text = compose.read_text()
    variable = ModelRunnerMemoryPolicy.variable(pool)
    policy = ModelRunnerLabHostTablePolicy()
    if store_value is not None:
        reader = home / policy.store_reader_home_relative
        reader.parent.mkdir(parents=True, exist_ok=True)
        reader.write_text(
            "import sys\n"
            f"if {variable!r} in sys.argv: print('export {variable}={store_value}')\n"
        )
    env = {
        name: "placeholder"
        for name in re.findall(r"\$\{([A-Z0-9_]+):\?", text)
        if name != variable
    }
    env |= {"HOME": str(home), "PATH": os.environ["PATH"]}
    prefix = policy.pool_env_prefix(text, signing_key=False)
    result = subprocess.run(
        [
            "bash",
            "-c",
            f'set -eu; {prefix} docker compose -f "$1" config --format json',
            "bash",
            str(compose),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    services = json.loads(result.stdout)["services"].values()
    return {
        int(service[key])
        for service in services
        for key in ("mem_limit", "memswap_limit")
    }


@pytest.mark.skipif(
    shutil.which("docker") is None, reason="docker CLI is not installed"
)
@pytest.mark.parametrize("pool", POOLS)
def test_compose_renders_the_contract_default(pool: str, tmp_path: Path) -> None:
    assert _rendered_limits(pool, tmp_path, None) == {14 * GIB}


@pytest.mark.skipif(
    shutil.which("docker") is None, reason="docker CLI is not installed"
)
def test_compose_renders_the_store_value_over_the_default(tmp_path: Path) -> None:
    assert _rendered_limits("hp053-ci-runner", tmp_path, "20g") == {20 * GIB}
