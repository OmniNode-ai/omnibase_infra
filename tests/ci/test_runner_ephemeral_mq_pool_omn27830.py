# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Ephemeral merge-queue pool expansion (OMN-27830).

Two new pools of eight ephemeral one-job merge-queue runners are added on hosts
``h201`` (prefix ``hp201-ci-mq-runner``) and ``h202`` (prefix ``hp202-ci-mq-runner``), alongside the existing four-runner
pools on h051 and h053.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "deploy-runners.sh"
FLEET = REPO_ROOT / "config" / "runner_fleet.yaml"

pytestmark = pytest.mark.unit

NEW_POOLS = [
    {
        "host": "h201",
        "prefix": "hp201-ci-mq-runner",
        "lane_host": "h201",
    },
    {
        "host": None,  # resolved from the fleet row that declares the pool
        "prefix": "hp202-ci-mq-runner",
        "lane_host": "h202",
    },
]

EXPECTED_LABELS = {"self-hosted", "omnibase-ci-mq", "linux", "x64", "arch-amd64"}
COUNT = 8


def _host_of(pool_info: dict) -> str:
    """The fleet row's own host string for the pool: the row is addressed by whatever the deploy flag takes."""
    config = load_runner_fleet_config(FLEET)
    host = config.host_of_runner(f"{pool_info['prefix']}-1")
    assert host is not None, f"no fleet host declares {pool_info['prefix']}"
    return host.host


def _compose_path(prefix: str) -> Path:
    return REPO_ROOT / "docker" / f"docker-compose.runners-{prefix}-ephemeral.yml"


def _services(compose: Path) -> dict[str, dict]:
    return yaml.safe_load(compose.read_text(encoding="utf-8"))["services"]


def _deploy(host: str, prefix: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "bash",
            str(SCRIPT),
            f"--host={host}",
            f"--pool={prefix}",
            "--ephemeral",
            "--dry-run",
            "--skip-build",
            f"--limit={COUNT}",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )


def test_fleet_declares_merge_queue_pools_on_at_least_four_hosts() -> None:
    config = load_runner_fleet_config(FLEET)

    # Existing pools on h051 and h053 must still declare 4 merge-queue runners.
    for existing_host, existing_prefix in [
        ("h051", "hp051-ci-mq-runner"),
        ("h053", "hp053-ci-mq-runner"),
    ]:
        host = next((h for h in config.hosts if h.host == existing_host), None)
        assert host is not None, f"host {existing_host} not found in fleet config"
        pool = next(
            (p for p in host.pools if p.runner_name_prefix == existing_prefix),
            None,
        )
        assert pool is not None, (
            f"pool {existing_prefix} not found on host {existing_host}"
        )
        assert pool.expected_count == 4, (
            f"{existing_prefix} expected_count changed from 4"
        )

    # New pools on h201 and h202 must declare 8 merge-queue runners.
    for new_pool in NEW_POOLS:
        host = next((h for h in config.hosts if h.host == _host_of(new_pool)), None)
        assert host is not None, (
            f"host of {new_pool['prefix']} not found in fleet config"
        )
        pool = next(
            (p for p in host.pools if p.runner_name_prefix == new_pool["prefix"]),
            None,
        )
        assert pool is not None, (
            f"pool {new_pool['prefix']} not found on host {new_pool['host']}"
        )
        assert pool.expected_count == COUNT, (
            f"{new_pool['prefix']} expected_count is not {COUNT}"
        )
        assert "merge-queue" in pool.classes, (
            f"{new_pool['prefix']} does not declare merge-queue class"
        )

    # Aggregate: at least 4 hosts with merge-queue, at least 16 total runners.
    hosts_with_mq = [h for h in config.hosts if h.declared_count("merge-queue") > 0]
    assert len(hosts_with_mq) >= 4, (
        f"expected >= 4 hosts with merge-queue runners, got {len(hosts_with_mq)}"
    )
    total_mq = sum(h.declared_count("merge-queue") for h in config.hosts)
    assert total_mq >= 16, f"expected >= 16 total merge-queue runners, got {total_mq}"


@pytest.mark.parametrize("pool_info", NEW_POOLS, ids=lambda p: p["prefix"])
def test_compose_declares_ephemeral_merge_queue_services(pool_info: dict) -> None:
    prefix = pool_info["prefix"]
    host = _host_of(pool_info)
    lane_host = pool_info["lane_host"]
    compose = _compose_path(prefix)

    assert compose.exists(), f"compose file {compose} does not exist"

    services = _services(compose)
    expected_names = sorted(f"{prefix}-eph-{n}" for n in range(1, COUNT + 1))
    assert sorted(services) == expected_names, (
        f"service names in {compose.name} do not match expected ephemeral set"
    )

    for name, svc in services.items():
        env = svc["environment"]

        # Ephemeral flag
        assert str(env["RUNNER_EPHEMERAL"]) in ("1", "true"), (
            f"{name}: RUNNER_EPHEMERAL is not set to 1/true"
        )

        # Runner name matches service name
        assert env["RUNNER_NAME"] == name, (
            f"{name}: RUNNER_NAME does not match service name"
        )

        # ONEX_LANE_HOST
        assert env["ONEX_LANE_HOST"] == lane_host, (
            f"{name}: ONEX_LANE_HOST is not {lane_host}"
        )

        # Restart policy
        assert svc.get("restart", "no") in ("no", False), (
            f"{name}: restart policy is not 'no'"
        )

        # Ephemeral label
        assert svc["labels"]["onex.runner.ephemeral"] == "true", (
            f"{name}: missing or incorrect onex.runner.ephemeral label"
        )

        # RUNNER_GROUP uses env-var expansion
        assert env["RUNNER_GROUP"].startswith("${MQ_RUNNER_GROUP:?"), (
            f"{name}: RUNNER_GROUP does not start with ${{MQ_RUNNER_GROUP:?"
        )

        # RUNNER_LABELS is exactly the expected set
        labels = set(env["RUNNER_LABELS"].split(","))
        assert labels == EXPECTED_LABELS, (
            f"{name}: RUNNER_LABELS {labels} != expected {EXPECTED_LABELS}"
        )

        # Memory limit
        assert svc.get("mem_limit") == "4g", f"{name}: mem_limit is not '4g'"

        # Token is never hardcoded
        assert env["RUNNER_TOKEN"] == "${RUNNER_TOKEN}", (
            f"{name}: RUNNER_TOKEN is not the env-var placeholder"
        )


@pytest.mark.parametrize("pool_info", NEW_POOLS, ids=lambda p: p["prefix"])
def test_deploy_runners_targets_ephemeral_merge_queue_services(pool_info: dict) -> None:
    host = _host_of(pool_info)
    prefix = pool_info["prefix"]
    compose = _compose_path(prefix)

    result = _deploy(host, prefix)
    assert result.returncode == 0, (
        f"deploy-runners.sh failed for {prefix} on {host}:\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )

    for n in range(1, COUNT + 1):
        assert f"{prefix}-eph-{n}" in result.stdout, (
            f"service {prefix}-eph-{n} not found in deploy output"
        )

    assert f"{prefix}-eph-{COUNT + 1}" not in result.stdout, (
        f"service {prefix}-eph-{COUNT + 1} should not appear in deploy output"
    )

    assert compose.name in result.stdout, (
        f"compose file {compose.name} not referenced in deploy output"
    )
