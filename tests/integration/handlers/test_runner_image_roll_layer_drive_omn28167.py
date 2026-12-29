# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28167: the roll's build floor is judged on the drive that holds the image and container layers.

With the containerd image store the layers sit under containerd's root, not under Docker's data root, and the two can be
different drives. The handler's own command runs here through its ``ssh`` path; ``docker``, ``containerd`` and ``df``
answer as shell functions, so each drive has a free space of its own.
"""

from __future__ import annotations

import shlex
import stat
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import (
    HandlerRunnerImageRoll,
    RunnerRollError,
)
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[3]

DATA_ROOT = "/second-drive/docker"
LAYER_ROOT = "/system-drive/containerd"
SNAPSHOT_STORE = "[[driver-type io.containerd.snapshotter.v1]]"
CLASSIC_STORE = "[[Backing Filesystem extfs] [Supports d_type true]]"
ROOMY_GB, FULL_GB = 500, 10


def _host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    store: str,
    layer_gb: int,
    data_gb: int,
    root_line: str = f"root = '{LAYER_ROOT}'",
    containerd_exit: int = 0,
    store_exit: int = 0,
) -> None:
    fakes = tmp_path / "fakes.sh"
    fakes.write_text(
        f"""
docker() {{
  case "$*" in
    *DockerRootDir*) echo "{DATA_ROOT}" ;;
    *DriverStatus*) echo "{store}"; return {store_exit} ;;
  esac
}}
containerd() {{
  echo "version = 3"
  echo {shlex.quote(root_line)}
  echo "state = '/run/containerd'"
  echo "  [plugins.other]"
  echo "    root = '{DATA_ROOT}'"
  return {containerd_exit}
}}
df() {{
  case "$2" in
    {LAYER_ROOT}) free={layer_gb} ;;
    {DATA_ROOT}) free={data_gb} ;;
    *) echo "df: $2: No such file or directory" >&2; return 1 ;;
  esac
  echo "Filesystem 1024-blocks Used Available Capacity Mounted"
  echo "/dev/x 1 1 $((free * 1024 * 1024)) 1% /"
}}
""",
        encoding="utf-8",
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh = bin_dir / "ssh"
    ssh.write_text(
        "#!/bin/bash\n"
        'for last; do :; done\nexport BASH_ENV="$FAKE_HOST"\nexec bash -c "$last"\n',
        encoding="utf-8",
    )
    ssh.chmod(ssh.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("FAKE_HOST", str(fakes))
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")


async def _check(tmp_path: Path) -> None:
    request = ModelRunnerImageRollRequest(
        host="h053",
        prefix="hp053-ci-runner",
        repo_root=ROOT,
        fleet_config=ROOT / "config/runner_fleet.yaml",
    )
    await HandlerRunnerImageRoll()._require_build_disk(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "root_line", [f"root = '{LAYER_ROOT}'", f'root = "{LAYER_ROOT}"']
)
async def test_a_full_layer_drive_refuses_the_build_beside_a_roomy_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root_line: str
) -> None:
    _host(
        tmp_path,
        monkeypatch,
        store=SNAPSHOT_STORE,
        layer_gb=FULL_GB,
        data_gb=ROOMY_GB,
        root_line=root_line,
    )
    with pytest.raises(RunnerRollError, match=f"{FULL_GB} GB of disk free"):
        await _check(tmp_path)


@pytest.mark.asyncio
async def test_a_roomy_layer_drive_builds_beside_a_full_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(
        tmp_path,
        monkeypatch,
        store=SNAPSHOT_STORE,
        layer_gb=ROOMY_GB,
        data_gb=FULL_GB,
    )
    await _check(tmp_path)


@pytest.mark.asyncio
async def test_the_classic_store_keeps_its_layers_under_the_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(
        tmp_path,
        monkeypatch,
        store=CLASSIC_STORE,
        layer_gb=ROOMY_GB,
        data_gb=FULL_GB,
    )
    with pytest.raises(RunnerRollError, match=f"{FULL_GB} GB of disk free"):
        await _check(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("root_line", "containerd_exit"), [("", 0), ("", 1), (None, 1)]
)
async def test_an_unread_layer_store_refuses_the_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    root_line: str | None,
    containerd_exit: int,
) -> None:
    """No root line, or a failed read, is never answered with the data root's figure."""
    _host(
        tmp_path,
        monkeypatch,
        store=SNAPSHOT_STORE,
        layer_gb=ROOMY_GB,
        data_gb=ROOMY_GB,
        root_line=f"root = '{LAYER_ROOT}'" if root_line is None else root_line,
        containerd_exit=containerd_exit,
    )
    with pytest.raises(RunnerRollError, match="could not be read"):
        await _check(tmp_path)


@pytest.mark.asyncio
async def test_an_unread_store_type_refuses_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store type that cannot be read is not taken for the classic store."""
    _host(
        tmp_path,
        monkeypatch,
        store="",
        layer_gb=ROOMY_GB,
        data_gb=ROOMY_GB,
        store_exit=1,
    )
    with pytest.raises(RunnerRollError, match="could not be read"):
        await _check(tmp_path)
