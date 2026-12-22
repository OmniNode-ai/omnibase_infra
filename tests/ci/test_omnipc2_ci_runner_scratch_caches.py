# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Every service of the pool keeps its job folders and caches on the declared fast volume, not in its layer.

A runner's writable layer grew to 10 to 17 GB of tool caches and filled the host's
root disk; then one copy per runner filled its SATA disk (OMN-28173). Each service carries a bind mount per tool, at the tool's default
path, because a service's own `volumes:` list replaces the anchor's (YAML merge
keys do not extend lists).
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest
import yaml

from tests.ci._runner_compose_text import RUNNER_HOME, read_runner_compose

COMPOSE = (
    Path(__file__).resolve().parents[2]
    / "docker"
    / "docker-compose.runners-omnipc2-ci-runner.yml"
)

CACHE_TARGETS = {
    "pip": f"{RUNNER_HOME}/.cache/pip",
    "pre-commit": f"{RUNNER_HOME}/.cache/pre-commit",
    "pnpm": f"{RUNNER_HOME}/.cache/pnpm",
    "ms-playwright": f"{RUNNER_HOME}/.cache/ms-playwright",
    "ci-envs": f"{RUNNER_HOME}/.cache/omni/ci-envs",
    "npm": f"{RUNNER_HOME}/.npm",
    "uv": f"{RUNNER_HOME}/.cache/uv",
}
ROOT = "/data/runners/general"


@pytest.fixture(scope="module")
def services() -> dict[str, dict[str, object]]:
    loaded: dict[str, dict[str, dict[str, object]]] = yaml.safe_load(
        read_runner_compose(COMPOSE)
    )
    return loaded["services"]


@pytest.mark.unit
def test_sixteen_runners_declared(services: dict[str, dict[str, object]]) -> None:
    assert sorted(services) == sorted(f"omnipc2-ci-runner-{n}" for n in range(1, 17))


@pytest.mark.unit
@pytest.mark.parametrize("n", range(1, 17))
def test_each_runner_binds_every_cache_to_the_one_copy_of_the_pool(
    services: dict[str, dict[str, object]], n: int
) -> None:
    volumes = services[f"omnipc2-ci-runner-{n}"]["volumes"]
    assert isinstance(volumes, list)
    for tool, target in CACHE_TARGETS.items():
        expected = f"{ROOT}/shared-cache/{tool}:{target}"
        assert expected in volumes, expected


@pytest.mark.unit
def test_creds_volume_is_kept(services: dict[str, dict[str, object]]) -> None:
    # OMN-26105: the service mounts the compose-local volume ``creds-<n>``, whose explicit ``name`` is the host volume
    # the entrypoint's credential cache has always lived in, so renaming the key moved no data.
    pool = COMPOSE.name.removeprefix("docker-compose.runners-").removesuffix(".yml")
    declared = yaml.safe_load(read_runner_compose(COMPOSE))["volumes"]
    for n in range(1, 17):
        volumes = services[f"{pool}-{n}"]["volumes"]
        assert isinstance(volumes, list)
        assert f"creds-{n}:{RUNNER_HOME}/.runner-creds" in volumes
        assert declared[f"creds-{n}"] == {"name": f"{pool}-{n}-creds"}


# OMN-20210: the job workspace and the TMPDIR that pytest and uv builds use.
JOB_DIR_TARGETS = {
    "work": f"{RUNNER_HOME}/actions-runner/_work",
    "tmp": str(PurePosixPath(RUNNER_HOME, "tmp")),
}


@pytest.mark.unit
@pytest.mark.parametrize("n", range(1, 17))
def test_each_runner_keeps_its_own_job_workspace_and_tmpdir(
    services: dict[str, dict[str, object]], n: int
) -> None:
    """Job checkouts, venvs and temp files are bind mounts, one folder per runner, off the slow disk."""
    volumes = services[f"omnipc2-ci-runner-{n}"]["volumes"]
    assert isinstance(volumes, list)
    for name, target in JOB_DIR_TARGETS.items():
        expected = f"{ROOT}/{n}/{name}:{target}"
        assert not any(str(v).startswith("/scratch/") for v in volumes)
        assert expected in volumes, expected
    environment = services[f"omnipc2-ci-runner-{n}"]["environment"]
    assert isinstance(environment, dict)
    assert environment["TMPDIR"] == JOB_DIR_TARGETS["tmp"]


@pytest.mark.unit
def test_no_bind_mount_hides_the_image_tmp(
    services: dict[str, dict[str, object]],
) -> None:
    """The image bakes omni-ci-bin and omni-ci-metadata under the root temp dir."""
    for n in range(1, 17):
        volumes = services[f"omnipc2-ci-runner-{n}"]["volumes"]
        assert isinstance(volumes, list)
        targets = [PurePosixPath(str(v).split(":")[1]) for v in volumes]
        assert PurePosixPath("/") / "tmp" not in targets


@pytest.mark.unit
def test_uv_copies_from_the_shared_cache(
    services: dict[str, dict[str, object]],
) -> None:
    """A hardlink cannot cross a mount, so uv is told to copy and does not try the link first (OMN-27865)."""
    assert len(services) == 16
    for service in services.values():
        environment = service["environment"]
        assert isinstance(environment, dict)
        assert environment["UV_CACHE_DIR"] == CACHE_TARGETS["uv"]
        assert environment["UV_LINK_MODE"] == "copy"
