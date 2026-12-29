# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28167: the h053 runners keep job folders and tool caches in declared volumes, each with a size limit.

Read 2026-12-29 on h053: the container engine's layer store is on the system drive, each general runner had written
up to 10.8 GB into its own layer (9.2 GB of it under the tool cache directory), and the merge-queue runners bound their
work folders (4.4 to 11 GB each) from the system drive. A named volume sits under the engine's data root, which the fleet
declares on the second fast drive (the host's one ``image_store`` volume).
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from omnibase_infra.enums.enum_host_volume_writer import EnumHostVolumeWriter
from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)
from tests.ci._runner_compose_text import RUNNER_HOME, read_runner_compose

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKER = REPO_ROOT / "docker"
FLEET = REPO_ROOT / "config" / "runner_fleet.yaml"
WORK = f"{RUNNER_HOME}/actions-runner/_work"
SECOND_DRIVE = "/mnt/h053-nvme2"
FIRST_DRIVE = "/mnt/h053-nvme/"
LIMIT_LABEL = "ai.omninode.size-limit-mb"
TMPDIR_NAME = "tmp"  # the runner's TMPDIR, a directory of its home
WORK_LIMIT = "RUNNER_WORK_VOLUME_MAX_MB"
TOOL_LIMIT = "RUNNER_TOOL_CACHE_VOLUME_MAX_MB"
POOLS = {"hp053-ci-runner": 12, "hp053-ci-mq-runner": 4}


def _document(prefix: str) -> dict[str, Any]:
    path = DOCKER / f"docker-compose.runners-{prefix}.yml"
    return cast("dict[str, Any]", yaml.safe_load(read_runner_compose(path)))


def _mounts(service: dict[str, Any]) -> dict[str, str]:
    """Target -> source of the short-form volumes, after YAML inheritance."""
    out: dict[str, str] = {}
    for volume in service["volumes"]:
        if isinstance(volume, str):
            source, _, target = volume.removesuffix(":ro").rpartition(":")
            out[target] = source
    return out


def _covering_source(mounts: dict[str, str], path: str) -> str | None:
    found = [t for t in mounts if path == t or path.startswith(f"{t}/")]
    return mounts[max(found, key=len)] if found else None


def test_the_engine_data_root_of_the_host_is_the_second_fast_drive() -> None:
    host = next(h for h in load_runner_fleet_config(FLEET).hosts if h.host == "h053")
    image_store = [
        v.mount for v in host.volumes if EnumHostVolumeWriter.IMAGE_STORE in v.writers
    ]
    assert image_store == [SECOND_DRIVE]


@pytest.mark.parametrize("prefix", POOLS)
def test_job_folder_and_tool_cache_are_own_volumes_with_a_limit(prefix: str) -> None:
    document = _document(prefix)
    services, declared = document["services"], document["volumes"]
    assert len(services) == POOLS[prefix]
    seen: list[str] = []
    for name, service in services.items():
        env, mounts = service["environment"], _mounts(service)
        tools = env.get("AGENT_TOOLSDIRECTORY", f"{WORK}/_tool")
        for path, limit_var in (
            (WORK, WORK_LIMIT),
            (tools, WORK_LIMIT if tools.startswith(WORK) else TOOL_LIMIT),
        ):
            source = _covering_source(mounts, path)
            assert source in declared, (name, path, source)
            assert declared[source]["name"] == source, (name, source)
            limit = declared[source]["labels"][LIMIT_LABEL]
            assert int(limit) > 0, (name, source)
            assert env[limit_var] == limit, (name, source, limit_var)
            seen.append(source)
    distinct = set(seen)
    per_runner = 1 if prefix.endswith("mq-runner") else 2
    assert len(distinct) == per_runner * POOLS[prefix], sorted(distinct)


@pytest.mark.parametrize("prefix", POOLS)
def test_no_job_folder_or_cache_is_bound_from_the_system_drive(prefix: str) -> None:
    for name, service in _document(prefix)["services"].items():
        for target, source in _mounts(service).items():
            if "/.cache/" in target or target.endswith(
                (f"/{TMPDIR_NAME}", "/.npm", "/_work")
            ):
                if source.startswith("/"):
                    assert source.startswith(FIRST_DRIVE), (name, target, source)


def _hook(prefix: str, tmp_path: Path) -> Path:
    content = _document(prefix)["configs"]["runner-job-completed"]["content"]
    path = tmp_path / "runner-job-completed.sh"
    path.write_text(content.replace("$$", "$"), encoding="utf-8")
    return path


def _aged(folder: Path, mib: int, age_days: int) -> Path:
    folder.mkdir(parents=True)
    (folder / "blob").write_bytes(os.urandom(mib * 1024 * 1024))
    stamp = time.time() - age_days * 86400
    os.utime(folder, (stamp, stamp))
    return folder


def _run(hook: Path, home: Path, **extra: str) -> None:
    env = {"PATH": os.environ["PATH"], "RUNNER_HOME": str(home), **extra}
    env["RUNNER_TERRAFORM_PLUGIN_CACHE_DIR"] = str(home / "no-shared-cache")
    result = subprocess.run(
        ["bash", "-e", str(hook)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("prefix", POOLS)
def test_a_tool_cache_over_its_limit_loses_the_oldest_version_first(
    prefix: str, tmp_path: Path
) -> None:
    home, tools = tmp_path / "actions-runner", tmp_path / "toolcache"
    (home / "_work").mkdir(parents=True)
    old = _aged(tools / "Python" / "3.11.0", mib=3, age_days=30)
    new = _aged(tools / "Python" / "3.12.0", mib=3, age_days=1)
    outside = _aged(tmp_path / "shared" / "kept", mib=3, age_days=90)
    (tools / "terraform-plugin-cache").symlink_to(outside.parent)

    _run(
        _hook(prefix, tmp_path),
        home,
        RUNNER_TOOL_CACHE=str(tools),
        **{TOOL_LIMIT: "4"},
    )

    assert not old.exists()
    assert new.is_dir()
    assert outside.is_dir()


@pytest.mark.parametrize("prefix", POOLS)
def test_a_work_folder_over_its_limit_drops_kept_state_but_not_the_temp_folder(
    prefix: str, tmp_path: Path
) -> None:
    home = tmp_path / "actions-runner"
    temp = _aged(home / "_work" / "_temp", mib=1, age_days=60)
    store = _aged(home / "_work" / ".pnpm-store", mib=6, age_days=30)

    _run(_hook(prefix, tmp_path), home, **{WORK_LIMIT: "4"})

    assert not store.exists()
    assert temp.is_dir()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can remove a read-only tree")
@pytest.mark.parametrize("prefix", POOLS)
def test_an_entry_the_runner_user_cannot_remove_is_trimmed_through_sudo(
    prefix: str, tmp_path: Path
) -> None:
    """The stand-in sudo unlocks and removes what it is given, as root would, and records how it was called."""
    home, shim = tmp_path / "actions-runner", tmp_path / "bin"
    # The kept pnpm store outlives the job-end clean, so only the trim can remove it.
    store = _aged(home / "_work" / ".pnpm-store", mib=6, age_days=30)
    shim.mkdir()
    calls = shim / "calls"
    (shim / "sudo").write_text(
        f'#!/bin/sh\nprintf \'%s\\n\' "$*" >> "{calls}"\n'
        'for last; do :; done\nchmod -R u+w -- "$last" && rm -rf -- "$last"\n'
    )
    (shim / "sudo").chmod(0o755)
    store.chmod(0o500)
    try:
        _run(
            _hook(prefix, tmp_path),
            home,
            PATH=f"{shim}{os.pathsep}{os.environ['PATH']}",
            **{WORK_LIMIT: "4"},
        )
        assert not store.exists()
        assert calls.read_text().splitlines() == [f"-n /bin/rm -rf -- {store}"]
    finally:
        if store.exists():
            store.chmod(0o700)


@pytest.mark.parametrize("prefix", POOLS)
def test_volumes_under_their_limit_are_kept(prefix: str, tmp_path: Path) -> None:
    home, tools = tmp_path / "actions-runner", tmp_path / "toolcache"
    store = _aged(home / "_work" / ".pnpm-store", mib=2, age_days=30)
    version = _aged(tools / "Python" / "3.12.0", mib=2, age_days=30)

    _run(
        _hook(prefix, tmp_path),
        home,
        RUNNER_TOOL_CACHE=str(tools),
        **{WORK_LIMIT: "64", TOOL_LIMIT: "64"},
    )

    assert store.is_dir()
    assert version.is_dir()


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", POOLS)
async def test_the_roll_recreates_one_idle_runner_and_leaves_a_busy_one(
    prefix: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The change way for these volumes: the real roll loop, with the host's answers replaced."""
    handler = HandlerRunnerImageRoll()
    busy, idle = f"{prefix}-1", f"{prefix}-2"
    recreated: list[str] = []

    async def prepared(*_args: object) -> str:
        return "sha256:new"

    async def idle_container(
        _request: object, name: str, _org: str
    ) -> tuple[str, str] | None:
        return None if name == busy else ("before", "sha256:old")

    async def not_stopped(_request: object, _name: str) -> None:
        return None

    async def recreate(_request: object, name: str, *_args: object) -> bool:
        recreated.append(name)
        return True

    async def online(*_args: object) -> bool:
        return True

    async def no_pause() -> None:
        return None

    monkeypatch.setattr(handler, "_prepare_image", prepared)
    monkeypatch.setattr(handler, "_idle_container", idle_container)
    monkeypatch.setattr(handler, "_stopped_container", not_stopped)
    monkeypatch.setattr(handler, "_recreate", recreate)
    monkeypatch.setattr(handler, "_wait_online", online)
    monkeypatch.setattr(handler, "_retry_pause", no_pause)
    token = tmp_path / "token"
    token.write_text("fixture-token")
    token.chmod(0o600)

    result = await handler._roll(
        ModelRunnerImageRollRequest(
            host="h053",
            prefix=prefix,
            repo_root=REPO_ROOT,
            fleet_config=FLEET,
            token_path=token,
            limit=1,
        ),
        targets=(busy, idle, f"{prefix}-3"),
        image_tag="test-image",
        token=b"fixture-token",
        org="Fixture",
        token_vars=("RUNNER_TOKEN",),
    )

    assert result.success is True, result.error_message
    assert recreated == [idle]
