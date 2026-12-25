# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28045: the CI runner pools take their memory from a measured contract default, overridable in the store.

Operator ruling 2026-12-21T12:03:22Z: a resource limit is configuration. The pools that were killed at a typed ``6g``
on the two large lab hosts carry no literal: their Compose files name one variable per pool, the node contract
holds its default, and the settings store overrides it.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from omnibase_infra.models.model_runner_config_drift_policy import (
    ModelRunnerConfigDriftPolicy,
)
from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)
from omnibase_infra.models.model_runner_memory_policy import ModelRunnerMemoryPolicy

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
POOLS = ("hp051-ci-runner", "hp051-omnibase-ci-runner", "hp053-ci-runner")
GIB = 1 << 30


def _compose_path(pool: str) -> Path:
    return REPO_ROOT / "docker" / f"docker-compose.runners-{pool}.yml"


@pytest.mark.parametrize("pool", POOLS)
def test_no_runner_of_the_pool_carries_a_literal_memory_limit(pool: str) -> None:
    services = yaml.safe_load(_compose_path(pool).read_text())["services"]
    variable = ModelRunnerMemoryPolicy.variable(pool)
    for name, service in services.items():
        for key in ("mem_limit", "memswap_limit"):
            assert str(service[key]).startswith(f"${{{variable}:?"), (name, key)


@pytest.mark.parametrize("pool", POOLS)
def test_the_contract_default_covers_the_measured_need_with_margin(pool: str) -> None:
    block = ModelRunnerMemoryPolicy.from_contract().containers[pool]
    # 6.4 GiB was the largest non-reclaimable charge at a kill (anon 1.43 plus shmem 4.97), a lower bound.
    assert block.need_bytes >= int(6.4 * GIB)
    assert block.limit_bytes >= 2 * block.need_bytes


def _exported(prefix: str, variable: str, home: Path, preset: str | None) -> str:
    env = {"HOME": str(home), "PATH": "/usr/bin:/bin"}
    if preset is not None:
        env[variable] = preset
    return subprocess.run(
        ["bash", "-c", f'set -eu; {prefix} printf %s "${variable}"'],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout


@pytest.mark.parametrize("pool", POOLS)
def test_compose_commands_export_the_contract_default(
    pool: str, tmp_path: Path
) -> None:
    prefix = ModelRunnerLabHostTablePolicy().pool_env_prefix(
        _compose_path(pool).read_text(), signing_key=False
    )
    variable = ModelRunnerMemoryPolicy.variable(pool)
    assert _exported(prefix, variable, tmp_path, None) == "14g"


def test_the_settings_store_value_overrides_the_contract_default(
    tmp_path: Path,
) -> None:
    policy = ModelRunnerLabHostTablePolicy()
    reader = tmp_path / policy.store_reader_home_relative
    reader.parent.mkdir(parents=True)
    # A stand-in for the store reader: it prints the export the real one prints for a name the store holds.
    reader.write_text("print('export RUNNER_MEM_LIMIT_HP053_CI_RUNNER=20g')\n")
    prefix = ModelRunnerMemoryPolicy.from_contract().env_prefix(
        _compose_path("hp053-ci-runner").read_text(), policy.store_read_fragment
    )
    variable = "RUNNER_MEM_LIMIT_HP053_CI_RUNNER"
    assert _exported(prefix, variable, tmp_path, None) == "20g"


def test_a_compose_file_that_names_no_pool_variable_gets_no_prefix() -> None:
    assert (
        ModelRunnerMemoryPolicy.from_contract().env_prefix(
            "services: {}", ModelRunnerLabHostTablePolicy().store_read_fragment
        )
        == ""
    )


def test_a_default_below_the_declared_need_is_refused() -> None:
    with pytest.raises(ValueError, match="below"):
        ModelRunnerMemoryPolicy.model_validate(
            {
                "containers": {
                    "p": {"limits": {"memory": "4Gi"}, "need": {"memory": "8Gi"}}
                }
            }
        )


def test_the_installer_script_exports_the_pool_variable_for_its_compose_commands() -> (
    None
):
    script = (REPO_ROOT / "scripts" / "deploy-runners.sh").read_text()
    assert "ModelRunnerMemoryPolicy" in script
    assert script.count("${RUNNER_MEM_ENV-}") == 3


@pytest.mark.parametrize(
    ("running", "expected"), [(6 * GIB, ("memory",)), (14 * GIB, ())]
)
def test_a_running_runner_on_another_limit_reads_as_drifted(
    running: int, expected: tuple[str, ...]
) -> None:
    """The roll recreates a runner on the current image only when it drifted, so a limit must count as drift."""
    rendered = json.dumps({"mem_limit": str(14 * GIB)})
    observed = json.dumps({"memory": running})
    assert ModelRunnerConfigDriftPolicy.drift(rendered, observed) == expected


def test_the_drift_filters_read_the_memory_limit_on_both_sides() -> None:
    assert "mem_limit" in ModelRunnerConfigDriftPolicy.RENDERED_FILTER
    assert "HostConfig.Memory" in ModelRunnerConfigDriftPolicy.RUNNING_FILTER
