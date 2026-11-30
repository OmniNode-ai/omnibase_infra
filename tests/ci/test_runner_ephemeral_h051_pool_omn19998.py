# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""h051's general pool as throwaway runners (OMN-19998, builds on OMN-22111).

OMN-22111 added only a proof pool under a test-only label. These tests pin the declared
path for a REAL pool: ``deploy-runners.sh --host=h051 --pool=hp051-omnibase-ci-runner
--ephemeral`` stands up one-job containers whose labels equal the persistent pool's, so
no workflow routing changes.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "deploy-runners.sh"
PREFIX = "hp051-omnibase-ci-runner"
PERSISTENT = REPO_ROOT / "docker" / f"docker-compose.runners-{PREFIX}.yml"
EPHEMERAL = REPO_ROOT / "docker" / f"docker-compose.runners-{PREFIX}-ephemeral.yml"

pytestmark = pytest.mark.unit


def _services(path: Path) -> dict[str, dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["services"]


def _labels(path: Path) -> set[str]:
    values = {svc["environment"]["RUNNER_LABELS"] for svc in _services(path).values()}
    assert len(values) == 1, f"{path.name}: pool services disagree on labels: {values}"
    return set(values.pop().split(","))


def test_ephemeral_pool_carries_the_persistent_pools_labels() -> None:
    assert _labels(EPHEMERAL) == _labels(PERSISTENT)
    assert "omnibase-ci" in _labels(EPHEMERAL)


def test_ephemeral_pool_declares_one_job_containers() -> None:
    services = _services(EPHEMERAL)
    assert len(services) == len(_services(PERSISTENT))
    for name, svc in services.items():
        assert name.startswith(f"{PREFIX}-eph-"), name
        assert str(svc["environment"]["RUNNER_EPHEMERAL"]) == "1", name
        assert svc["environment"]["RUNNER_NAME"] == name
        assert svc.get("restart", "no") in ("no", False), name
        assert svc["labels"]["onex.runner.ephemeral"] == "true", name
        assert int(svc["labels"]["onex.runner.cache-cap-gb"]) > 0, name
        for vol in svc["volumes"]:
            text = vol if isinstance(vol, str) else vol["target"]
            assert "_work" not in text, f"{name}: persistent job folder {vol!r}"
            assert ".runner-creds" not in text, f"{name}: persistent creds {vol!r}"


def test_ephemeral_pool_keeps_the_persistent_pools_limits() -> None:
    base = next(iter(_services(PERSISTENT).values()))
    for name, svc in _services(EPHEMERAL).items():
        for key in ("mem_limit", "memswap_limit", "cpus", "cgroup_parent", "image"):
            assert svc[key] == base[key], f"{name}: {key}"


def _deploy(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )


def test_deploy_runners_ephemeral_mode_targets_the_ephemeral_services() -> None:
    result = _deploy(
        "--host=h051",
        f"--pool={PREFIX}",
        "--ephemeral",
        "--dry-run",
        "--skip-build",
        "--limit=1",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"Targets: {PREFIX}-eph-1" in result.stdout
    assert EPHEMERAL.name in result.stdout


def test_deploy_runners_persistent_mode_is_unchanged() -> None:
    """Control: without --ephemeral the persistent file and names are used."""
    result = _deploy(
        "--host=h051", f"--pool={PREFIX}", "--dry-run", "--skip-build", "--limit=1"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"Targets: {PREFIX}-1" in result.stdout
    assert "-eph-" not in result.stdout


def test_deploy_runners_ephemeral_needs_a_pool() -> None:
    result = _deploy("--ephemeral", "--dry-run", "--skip-build")
    assert result.returncode != 0
    assert "--ephemeral" in result.stderr
