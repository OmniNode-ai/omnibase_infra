# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Every declared runner pool has a git mirror declared for its host (OMN-28212).

A runner job seeds its workspace from a mirror on its own host and fails open
without one, so a pool with no mirror shows up nowhere but in GitHub traffic.
The pools of one host share that host's mirror.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
FLEET_CONFIG = REPO_ROOT / "config" / "runner_fleet.yaml"
PRIMARY_COMPOSE = "docker-compose.runners.yml"


def _fleet() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(FLEET_CONFIG.read_text(encoding="utf-8"))
    return loaded


def _prefixes(row: dict[str, Any]) -> list[str]:
    pools = row.get("pools", [])
    return [row["runner_name_prefix"], *(pool["runner_name_prefix"] for pool in pools)]


def _pools_without_mirror(fleet: dict[str, Any]) -> list[str]:
    """Name every pool whose host declares no mirror, or one with missing units."""
    missing: list[str] = []
    for row in fleet["hosts"]:
        units = (row.get("git_mirror") or {}).get("units", [])
        complete = all((REPO_ROOT / unit).is_file() for unit in units)
        names = " ".join(Path(unit).name for unit in units)
        if not (complete and "daemon" in names and "refresh" in names):
            missing.extend(_prefixes(row))
    return missing


def _compose_files(fleet: dict[str, Any], row: dict[str, Any]) -> list[Path]:
    """The compose file of each pool that runs containers on this host."""
    primary = row["host"] == fleet["runner_host"]
    files: list[Path] = []
    for index, pool in enumerate([row, *row.get("pools", [])]):
        if not pool["expected_count"]:
            continue
        default = f"docker-compose.runners-{pool['runner_name_prefix']}.yml"
        if primary:
            default = PRIMARY_COMPOSE
        name = row.get("compose_file", default) if index == 0 else default
        files.append(REPO_ROOT / "docker" / name)
    return files


def test_every_declared_pool_has_a_git_mirror_for_its_host() -> None:
    assert _pools_without_mirror(_fleet()) == []


@pytest.mark.parametrize("index", range(len(_fleet()["hosts"])))
def test_a_host_that_loses_its_mirror_is_reported_with_all_its_pools(
    index: int,
) -> None:
    fleet = copy.deepcopy(_fleet())
    row = fleet["hosts"][index]
    row.pop("git_mirror", None)
    assert set(_prefixes(row)) <= set(_pools_without_mirror(fleet))


def test_a_declared_unit_that_does_not_exist_is_not_a_mirror() -> None:
    fleet = copy.deepcopy(_fleet())
    row = fleet["hosts"][0]
    row["git_mirror"] = {"units": ["docker/runners/no-such-daemon-refresh.service"]}
    assert set(_prefixes(row)) <= set(_pools_without_mirror(fleet))


def test_each_pool_is_pointed_at_the_address_its_mirror_listens_on() -> None:
    """A host whose mirror is not at the pre-seed's default says so in compose."""
    fleet = _fleet()
    for row in fleet["hosts"]:
        client_host = (row.get("git_mirror") or {}).get("client_host", "")
        if not client_host:
            continue
        for compose_file in _compose_files(fleet, row):
            services = yaml.safe_load(compose_file.read_text(encoding="utf-8"))[
                "services"
            ]
            for name, service in services.items():
                environment = service["environment"]
                assert environment.get("OMNI_GIT_MIRROR_HOST") == client_host, name


def test_the_fleet_model_accepts_the_declared_mirrors() -> None:
    from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
        ModelRunnerFleetConfig,
    )

    config = ModelRunnerFleetConfig.model_validate(_fleet())
    assert all(host.git_mirror is not None for host in config.hosts)
