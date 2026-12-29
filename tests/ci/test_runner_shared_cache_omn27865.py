# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27865: the two general pools keep ONE copy of each tool cache per host, and clean each job's work folder.

Read 2026-12-18: h053 runs 12 general runners and h051 runs 16, and each held its own pre-commit cache (12.7 GiB), uv cache (8 to
20.6 GiB), npm cache (2.6 GiB), a toolcache volume (7 to 8 GiB) and the last job's checkouts: 18 to 49 GiB per runner, 28 runners.
The caches are the same files in every runner. The pool compose files now bind each cache once, from ``shared-cache/<name>``,
and no runner has a toolcache volume (the image is the one copy). uv copies out of its shared cache (``UV_LINK_MODE=copy``)
because a hardlink cannot cross a mount.

OMN-28167: the h053 pool is the exception for two folders. Each of its runners has a named work volume and a named tool cache
volume, each with a size limit, so that neither is written to the system drive.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

pytestmark = pytest.mark.unit

DOCKER = Path(__file__).resolve().parents[2] / "docker"
HOME = "${RUNNER_USER_HOME:-/home/runner}"
POOLS = {
    "hp053-ci-runner": (
        "docker-compose.runners-hp053-ci-runner.yml",
        "/mnt/h053-nvme/runners/hp053-ci-runner",
        12,
    ),
    "hp051-omnibase-ci-runner": (
        "docker-compose.runners-hp051-omnibase-ci-runner.yml",
        "/mnt/h051-nvme/runners/hp051-omnibase-ci-runner",
        16,
    ),
}
SHARED = {
    f"{HOME}/.cache/pip": "pip",
    f"{HOME}/.cache/pre-commit": "pre-commit",
    f"{HOME}/.cache/pnpm": "pnpm",
    f"{HOME}/.cache/ms-playwright": "ms-playwright",
    f"{HOME}/.cache/omni/ci-envs": "ci-envs",
    f"{HOME}/.npm": "npm",
    f"{HOME}/.cache/uv": "uv",
}
SCRATCH = "tmp"
# OMN-28167: pools whose work folder and tool cache are named volumes of the runner.
NAMED_VOLUME_POOLS = {"hp053-ci-runner"}
PER_RUNNER = {f"{HOME}/actions-runner/_work": "work", f"{HOME}/{SCRATCH}": SCRATCH}


def _document(prefix: str) -> dict[str, Any]:
    return cast(
        "dict[str, Any]",
        yaml.safe_load((DOCKER / POOLS[prefix][0]).read_text(encoding="utf-8")),
    )


def _binds(service: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for volume in service["volumes"]:
        if isinstance(volume, str):
            source, _, target = volume.partition(":")
            out[target] = source
    return out


@pytest.mark.parametrize("prefix", POOLS)
def test_every_runner_binds_the_same_one_copy_of_each_cache(prefix: str) -> None:
    _, root, count = POOLS[prefix]
    services = _document(prefix)["services"]
    assert len(services) == count
    for name, service in services.items():
        binds = _binds(service)
        for target, cache in SHARED.items():
            assert binds[target] == f"{root}/shared-cache/{cache}", (name, target)


@pytest.mark.parametrize("prefix", POOLS)
def test_a_runner_still_owns_its_own_workspace_and_tmpdir(prefix: str) -> None:
    _, root, count = POOLS[prefix]
    services = _document(prefix)["services"]
    for target, folder in PER_RUNNER.items():
        sources = {name: _binds(s)[target] for name, s in services.items()}
        assert len(set(sources.values())) == count, target
        for name, source in sources.items():
            number = name.rsplit("-", 1)[1]
            if folder == "work" and prefix in NAMED_VOLUME_POOLS:
                assert source == f"{name}-work", (name, target)
            else:
                assert source == f"{root}/{number}/{folder}", (name, target)


@pytest.mark.parametrize("prefix", POOLS)
def test_the_tool_cache_is_the_image_copy_or_the_runners_own_declared_volume(
    prefix: str,
) -> None:
    document = _document(prefix)
    owned = prefix in NAMED_VOLUME_POOLS
    declared = [v for v in document["volumes"] if v.endswith("-toolcache")]
    assert sorted(declared) == sorted(
        f"{name}-toolcache" for name in document["services"] if owned
    )
    for name, service in document["services"].items():
        expected = f"{name}-toolcache" if owned else None
        assert _binds(service).get("/opt/hostedtoolcache") == expected, name
        assert len([v for v in service["volumes"] if "toolcache" in str(v)]) == int(
            owned
        ), name
        assert service["environment"]["AGENT_TOOLSDIRECTORY"] == "/opt/hostedtoolcache"


@pytest.mark.parametrize("prefix", POOLS)
def test_uv_reads_the_shared_cache_and_copies_out_of_it(prefix: str) -> None:
    for service in _document(prefix)["services"].values():
        env = service["environment"]
        assert env["UV_CACHE_DIR"] == f"{HOME}/.cache/uv"
        assert env["UV_LINK_MODE"] == "copy"


@pytest.mark.parametrize("prefix", POOLS)
def test_the_pool_runs_the_post_job_clean_as_the_runner_job_completed_hook(
    prefix: str,
) -> None:
    document = _document(prefix)
    target = "/usr/local/bin/runner-job-completed.sh"
    assert "runner-job-completed" in document["configs"]
    for name, service in document["services"].items():
        assert service["environment"]["ACTIONS_RUNNER_HOOK_JOB_COMPLETED"] == target
        assert {
            "source": "runner-job-completed",
            "target": target,
        } in service["configs"], name
