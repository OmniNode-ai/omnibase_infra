# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""h053's release throwaway pool (OMN-27830, builds on OMN-19998 and OMN-22111).

``deploy-runners.sh --host=h053 --pool=hp053-omnibase-ci-runner --ephemeral`` stands up eight one-job containers in
the ``release-omninode-infra`` runner group, with the h053 paths on the host's second NVMe and the same label routing
as the other ``omnibase-ci`` pools.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "deploy-runners.sh"
HOST = "h053"
PREFIX = "hp053-omnibase-ci-runner"
GROUP = "release-omninode-infra"
COUNT = 8
EPHEMERAL = REPO_ROOT / "docker" / f"docker-compose.runners-{PREFIX}-ephemeral.yml"
FLEET = REPO_ROOT / "config" / "runner_fleet.yaml"

pytestmark = pytest.mark.unit


def _services() -> dict[str, dict]:
    return yaml.safe_load(EPHEMERAL.read_text(encoding="utf-8"))["services"]


def _deploy(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )


def test_fleet_declares_the_pool_on_h053_with_eight_replicas() -> None:
    config = load_runner_fleet_config(FLEET)
    host = next(h for h in config.hosts if h.host == HOST)
    pool = next(p for p in host.pools if p.runner_name_prefix == PREFIX)
    assert pool.expected_count == COUNT
    # A class of its own: the release group is not the general floor, so the `action` count stays the persistent pool's.
    assert pool.classes == ("release-ephemeral",)
    assert host.declared_count("release-ephemeral") == COUNT
    assert host.declared_count("action") == 12


def test_pool_declares_eight_one_job_containers_named_eph_n() -> None:
    services = _services()
    assert sorted(services) == sorted(f"{PREFIX}-eph-{n}" for n in range(1, COUNT + 1))
    for name, svc in services.items():
        env = svc["environment"]
        assert str(env["RUNNER_EPHEMERAL"]) in ("1", "true"), name
        assert env["RUNNER_NAME"] == name
        assert env["ONEX_LANE_HOST"] == HOST
        assert svc.get("restart", "no") in ("no", False), name
        assert svc["labels"]["onex.runner.ephemeral"] == "true", name


def test_pool_registers_in_the_release_group_with_omnibase_ci_labels() -> None:
    for name, svc in _services().items():
        env = svc["environment"]
        assert env["RUNNER_GROUP"] == GROUP, name
        labels = set(env["RUNNER_LABELS"].split(","))
        assert {"self-hosted", "omnibase-ci", "arch-amd64"} <= labels, name


def test_group_is_declared_once_not_copied_into_every_service() -> None:
    text = EPHEMERAL.read_text(encoding="utf-8")
    assert text.count("RUNNER_GROUP: " + GROUP) == 1


def test_pool_paths_are_on_the_h053_second_nvme_and_no_h051_path() -> None:
    for svc in _services().values():
        for vol in svc["volumes"]:
            if isinstance(vol, str):
                source = vol.split(":", 1)[0]
            else:
                source = str(vol.get("source", ""))
            if "runners/" in source and "ephemeral-cache" in source:
                assert source.startswith(f"/mnt/h053-nvme2/runners/{PREFIX}/"), source
            assert "_work" not in source
            assert ".runner-creds" not in source


def test_pool_runs_the_pool_image_never_latest() -> None:
    version, identity = HandlerRunnerImageRoll._image_lock(REPO_ROOT)
    for name, svc in _services().items():
        assert svc["image"] == f"omninode-runner-{PREFIX}:v{version}-{identity}", name


def test_pool_never_prints_or_commits_a_token() -> None:
    for svc in _services().values():
        assert svc["environment"]["RUNNER_TOKEN"] == "${RUNNER_TOKEN}"


def test_deploy_runners_targets_the_h053_ephemeral_services() -> None:
    result = _deploy(
        f"--host={HOST}",
        f"--pool={PREFIX}",
        "--ephemeral",
        "--dry-run",
        "--skip-build",
        f"--limit={COUNT}",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for n in range(1, COUNT + 1):
        assert f"{PREFIX}-eph-{n}" in result.stdout
    assert f"{PREFIX}-eph-{COUNT + 1}" not in result.stdout
    assert EPHEMERAL.name in result.stdout
