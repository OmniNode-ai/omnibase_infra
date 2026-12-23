# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A runner folder goes only to a volume its host declares for it, and never to one past its mark (OMN-28173).

One pool of 20 runners sat on a slow disk past its mark while the same host's fast volume had 338 GB free: every path
was written by hand in a Compose file and compared with nothing.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from omnibase_infra.enums.enum_host_volume_writer import EnumHostVolumeWriter
from omnibase_infra.handlers.handler_deploy_runners import HandlerDeployRunners
from omnibase_infra.models.model_deploy_runners_request import ModelDeployRunnersRequest
from omnibase_infra.models.model_runner_host_volume import ModelRunnerHostVolume
from omnibase_infra.models.model_runner_host_volume_policy import (
    ModelRunnerHostVolumePolicy,
)
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)
from tests.ci._runner_compose_text import RUNNER_HOME
from tests.helpers.runner_volumes import asked_paths

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / "config" / "runner_fleet.yaml"
WORK, CACHE = EnumHostVolumeWriter.RUNNER_WORK, EnumHostVolumeWriter.RUNNER_CACHE
VOLUMES = tuple(
    ModelRunnerHostVolume.model_validate(row)
    for row in (
        {"mount": "/fast", "kind": "nvme", "writers": ["runner_work", "runner_cache"]},
        {"mount": "/slow", "kind": "ssd", "writers": ["lane_workspace"]},
    )
)
POLICY = ModelRunnerHostVolumePolicy(host="build-host", declared=VOLUMES)


def _reading(
    path: str, mount: str, used: int = 50, stored: str = "", source: str = "/dev/x"
) -> str:
    free_kb = 40 * 1024 * 1024
    return f"volumes\t{stored}\n{path}\t{mount}\t{used}\t{free_kb}\t{source}\n"


def test_host_volume_declaration_lets_a_declared_writer_through() -> None:
    assert (
        POLICY.refusal({"/fast/1/work": WORK}, _reading("/fast/1/work", "/fast"))
        is None
    )


def test_host_volume_declaration_is_replaced_by_the_store_value() -> None:
    stored = json.dumps([{"mount": "/new", "kind": "nvme", "writers": ["runner_work"]}])
    writers = {"/new/1/work": WORK}
    assert (
        POLICY.refusal(writers, _reading("/new/1/work", "/new", stored=stored)) is None
    )
    refused = POLICY.refusal(
        {"/fast/1/work": WORK}, _reading("/fast/1/work", "/fast", stored=stored)
    )
    assert refused is not None
    assert "RUNNER-VOLUME-UNDECLARED" in refused
    assert "setting=settings store RUNNER_HOST_VOLUMES" in refused


@pytest.mark.parametrize(
    ("mount", "used", "code"),
    [
        ("/other", 10, "RUNNER-VOLUME-UNDECLARED"),
        ("/slow", 10, "RUNNER-VOLUME-WRITER"),
        ("/fast", 85, "RUNNER-VOLUME-FULL"),
    ],
)
def test_writer_volume_refused_names_the_volume_its_room_and_the_setting(
    mount: str, used: int, code: str
) -> None:
    path = f"{mount}/shared-cache/uv"
    refused = POLICY.refusal({path: CACHE}, _reading(path, mount, used))
    assert refused is not None
    assert code in refused
    for part in (
        f"volume={mount} ",
        f"used={used}%",
        "free=40GiB",
        "runner_fleet.yaml",
    ):
        assert part in refused


def test_a_folder_in_memory_needs_no_declared_disk_and_keeps_the_mark() -> None:
    path = "/slow/1/tmp"
    fits = _reading(path, path, 10, source="tmpfs")
    full = _reading(path, path, 90, source="tmpfs")
    assert POLICY.refusal({path: WORK}, fits) is None
    assert "RUNNER-VOLUME-FULL" in (POLICY.refusal({path: WORK}, full) or "")


def test_writer_volume_refused_when_a_folder_was_not_read() -> None:
    refused = POLICY.refusal({"/fast/1/work": WORK}, "volumes\t\n")
    assert refused is not None
    assert "RUNNER-VOLUME-UNREAD" in refused


def test_the_reading_runs_and_takes_the_nearest_existing_parent(tmp_path: Path) -> None:
    missing = str(tmp_path / "not" / "yet")
    script = POLICY.reading_script((missing,), lambda _names: "")
    done = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=True
    )
    first, row = done.stdout.splitlines()
    assert first == "volumes\t"
    path, mount, used, free_kb, source = row.split("\t")
    assert source
    assert path == missing
    assert Path(mount).is_dir()
    assert int(used) <= 100
    assert int(free_kb) >= 0


class Host(HandlerDeployRunners):
    """ssh replaced: Compose renders one runner, and the volume reading is what the test says."""

    def __init__(self, source: str, mount: str, used: int) -> None:
        self.source, self.mount, self.used = source, mount, used
        self.installed: list[str] = []

    async def _remote(self, host: str, command: str, timeout: int) -> str:
        if "df -Pk" in command:
            return "".join(
                _reading(path, self.mount, self.used) for path in asked_paths(command)
            )
        if "compose" in command and "config" in command:
            target = f"{RUNNER_HOME}/actions-runner/_work"
            volume = {"type": "bind", "source": self.source, "target": target}
            service = {"environment": {}, "volumes": [volume]}
            return json.dumps({"services": {"pool-1": service}})
        self.installed.append(command)
        return "directory:1001:755\n"


async def _install(
    tmp_path: Path, host: Host, volumes: list[dict[str, object]]
) -> tuple[bool, str, tuple[str, ...]]:
    fleet = yaml.safe_load(FLEET.read_text(encoding="utf-8"))
    row = next(h for h in fleet["hosts"] if "volumes" in h)
    row["volumes"] = volumes
    (tmp_path / "fleet.yaml").write_text(yaml.safe_dump(fleet))
    (tmp_path / "pool.yml").write_text("services: {}\n")
    result = await host.handle(
        ModelDeployRunnersRequest(
            host=row["host"],
            host_dir="/srv/runners",
            compose_file=str(tmp_path / "pool.yml"),
            prefix="pool",
            count=1,
            secondary=True,
            fleet_config=str(tmp_path / "fleet.yaml"),
        )
    )
    return result.success, result.error_message or "", tuple(result.warnings)


@pytest.mark.asyncio
async def test_writer_volume_refused_before_any_folder_is_made(tmp_path: Path) -> None:
    declared = [{"mount": "/fast", "kind": "nvme", "writers": ["runner_work"]}]
    wrong, full = Host("/slow/1/work", "/slow", 10), Host("/fast/1/work", "/fast", 90)
    for host, code in ((wrong, "UNDECLARED"), (full, "FULL")):
        success, message, _ = await _install(tmp_path, host, declared)
        assert success is False
        assert f"RUNNER-VOLUME-{code}" in message
        assert host.installed == []
    success, message, _ = await _install(
        tmp_path, Host("/fast/1/work", "/fast", 10), declared
    )
    assert (success, message) == (True, "")


@pytest.mark.asyncio
async def test_a_host_that_declares_no_volumes_says_it_was_not_checked(
    tmp_path: Path,
) -> None:
    success, _, warnings = await _install(tmp_path, Host("/x/1/work", "/", 10), [])
    assert success is True
    assert any("RUNNER-VOLUME-UNCHECKED" in warning for warning in warnings)


def test_rendered_from_host_volumes_every_pool_folder_is_on_a_declared_volume() -> None:
    """Each shipped pool of a host that declares volumes keeps its folders under a mount that names the writer."""
    checked = 0
    for row in load_runner_fleet_config(FLEET).hosts:
        if not row.volumes:
            continue
        prefixes = [row.runner_name_prefix, *(p.runner_name_prefix for p in row.pools)]
        for prefix in prefixes:
            compose = ROOT / "docker" / f"docker-compose.runners-{prefix}.yml"
            for line in compose.read_text(encoding="utf-8").splitlines():
                source, _, target = line.strip().removeprefix("- ").partition(":")
                if not source.startswith("/") or not target.startswith("${RUNNER_USER"):
                    continue
                cache = "/.cache/" in target or target.endswith("/.npm")
                if not cache and not target.endswith("/_work"):
                    continue
                volume = max(
                    (v for v in row.volumes if Path(source).is_relative_to(v.mount)),
                    key=lambda v: len(v.mount),
                )
                writer = CACHE if cache else WORK
                # A linked folder (one host links /data/scratch to its other fast volume) is read at install, not here.
                if not source.startswith("/data/scratch/"):
                    assert writer in volume.writers, (prefix, source, volume.mount)
                    checked += 1
    assert checked > 100
