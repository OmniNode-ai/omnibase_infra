# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""h051's general pool as throwaway runners (OMN-19998, builds on OMN-22111).

OMN-22111 added only a proof pool under a test-only label. These tests pin the declared
path for a REAL pool: ``deploy-runners.sh --host=h051 --pool=hp051-omnibase-ci-runner
--ephemeral`` stands up one-job containers whose labels equal the persistent pool's, so
no workflow routing changes.
"""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from pathlib import Path

import pytest
import yaml

from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll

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
        for key in ("mem_limit", "memswap_limit", "cpus", "cgroup_parent"):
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


def _pool_image() -> str:
    """The tag the persistent pool's image roll builds and recreates from."""
    version, identity = HandlerRunnerImageRoll._image_lock(REPO_ROOT)
    return f"omninode-runner-{PREFIX}:v{version}-{identity}"


def test_ephemeral_pool_runs_the_persistent_pools_image_never_latest() -> None:
    """h051 holds only the per-pool versioned image; a separate latest is never pulled."""
    for name, svc in _services(EPHEMERAL).items():
        assert svc["image"] == _pool_image(), name
        assert not svc["image"].endswith(":latest"), name


def test_deploy_runners_ephemeral_builds_the_pool_image_not_latest() -> None:
    result = _deploy(
        "--host=h051", f"--pool={PREFIX}", "--ephemeral", "--dry-run", "--limit=1"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"build_runner_image.sh --tag {_pool_image()}" in result.stdout
    assert "omninode-runner:latest" not in result.stdout


def test_deploy_runners_persistent_mode_still_builds_latest() -> None:
    """Control: the persistent stand-up path keeps its build tag."""
    result = _deploy("--host=h051", f"--pool={PREFIX}", "--dry-run", "--limit=1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "build_runner_image.sh --tag omninode-runner:latest" in result.stdout


@pytest.mark.parametrize(
    ("extra_args", "manifest"),
    [
        pytest.param([], PERSISTENT, id="persistent"),
        pytest.param(["--ephemeral"], EPHEMERAL, id="ephemeral"),
    ],
)
def test_dry_run_compose_services_match_the_manifest_once_per_slot(
    extra_args: list[str], manifest: Path
) -> None:
    """OMN-27731: every declared service is launched by name, once, in both modes."""
    result = _deploy(
        "--host=h051",
        f"--pool={PREFIX}",
        *extra_args,
        "--dry-run",
        "--skip-build",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    launched = re.findall(r"\bup -d --no-deps --force-recreate (\S+)", result.stdout)
    assert Counter(launched) == Counter(_services(manifest).keys())
    assert f"/{manifest.name} up -d" in result.stdout
