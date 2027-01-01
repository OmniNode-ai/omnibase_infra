# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28167: the roll's build floor is judged on the drive that holds the image and container layers.

With the containerd image store the layers sit under containerd's root, not under Docker's data root, and the two can be
different drives. The handler's own command runs here through its ``ssh`` path; ``docker``, ``containerd`` and ``df``
answer as shell functions, so each drive has a free space of its own.

A volume backed by a host folder is not created by the engine, so the roll and the deploy preparation create the
folder before a runner that mounts it is recreated.
"""

from __future__ import annotations

import json
import re
import shlex
import stat
from pathlib import Path

import pytest
import yaml

from omnibase_infra.handlers.handler_deploy_runners import HandlerDeployRunners
from omnibase_infra.handlers.handler_runner_image_roll import (
    _BUSY,
    HandlerRunnerImageRoll,
    RunnerRollError,
)
from omnibase_infra.models.model_deploy_runners_request import ModelDeployRunnersRequest
from omnibase_infra.models.model_runner_drain_policy import ModelRunnerDrainPolicy
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_lab_host_table_result import (
    ModelRunnerLabHostTableResult,
)
from tests.ci._runner_compose_text import RUNNER_HOME
from tests.helpers.runner_volumes import roomy_volumes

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


SCRATCH = "tmp"  # the runner's TMPDIR, a directory of its home
H051_POOL = "hp051-omnibase-ci-runner"
H051_ROOT = f"/mnt/h051-nvme/runners/{H051_POOL}"
H051_COMPOSE = ROOT / f"docker/docker-compose.runners-{H051_POOL}.yml"


async def _recreate_script(
    host: str, prefix: str, name: str, monkeypatch: pytest.MonkeyPatch
) -> str:
    """The script the roll sends to the host to recreate one running runner."""
    handler = HandlerRunnerImageRoll()
    sent: list[str] = []

    async def remote(_host: str, script: str, **_kwargs: object) -> tuple[int, str]:
        sent.append(script)
        return 0, ""

    monkeypatch.setattr(handler, "_remote", remote)
    request = ModelRunnerImageRollRequest(
        host=host,
        prefix=prefix,
        repo_root=ROOT,
        fleet_config=ROOT / "config/runner_fleet.yaml",
    )
    assert await handler._recreate(
        request, name, "previous", b"", "test-image", ("RUNNER_TOKEN",)
    )
    (script,) = sent
    return script


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("host", "prefix", "root", "folders"),
    [
        ("h051", H051_POOL, H051_ROOT, ("work",)),
        (
            "h053",
            "hp053-ci-runner",
            "/mnt/h053-nvme/runners/hp053-ci-runner",
            ("toolcache", "work"),
        ),
    ],
)
async def test_the_roll_creates_the_backing_folders_before_it_stops_the_runner(
    host: str,
    prefix: str,
    root: str,
    folders: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = await _recreate_script(host, prefix, f"{prefix}-3", monkeypatch)

    stop = ModelRunnerDrainPolicy(wait_seconds=0).drain_then_stop('"$current"', _BUSY)
    for folder in folders:
        created = f"sudo -n install -d -o 1001 -m 755 -- {root}/3/{folder}\n"
        assert created in script
        assert script.index(created) < script.index(stop)
    temp = f"sudo -n install -d -o 1001 -m 1777 -- {root}/3/tmp\n"
    assert temp in script
    assert script.index(temp) < script.index(stop)


@pytest.mark.asyncio
async def test_the_roll_creates_no_folder_for_a_volume_under_the_data_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # This pool still uses an ordinary named volume with no backing folder; only its temp folder is prepared.
    script = await _recreate_script(
        "h051", "hp051-ci-runner", "hp051-ci-runner-3", monkeypatch
    )

    assert "-m 755 --" not in script


def _rendered_h051() -> str:
    """What ``docker compose config --format json`` prints for the pool's volumes."""
    document = yaml.safe_load(H051_COMPOSE.read_text(encoding="utf-8"))
    services = {}
    for name, service in document["services"].items():
        volumes = []
        for volume in service["volumes"]:
            if not isinstance(volume, str):
                continue
            # The interpolation carries a ":-", so it is expanded before the entry is split.
            expanded = re.sub(r"\$\{RUNNER_USER_HOME[^}]*\}", RUNNER_HOME, volume)
            source, _, target = expanded.removesuffix(":ro").rpartition(":")
            kind = "bind" if source.startswith(("/", ".")) else "volume"
            volumes.append({"type": kind, "source": source, "target": target})
        services[name] = {
            "environment": {"TMPDIR": f"{RUNNER_HOME}/{SCRATCH}"},
            "volumes": volumes,
        }
    return json.dumps({"services": services, "volumes": document["volumes"]})


class _FakeHost(HandlerDeployRunners):
    """ssh replaced by an in-memory host: ``install -d`` records owner and mode, ``stat`` reads them back."""

    def __init__(self, *, first_device: str = "") -> None:
        self.dirs: dict[str, tuple[int, str]] = {}
        document = json.loads(_rendered_h051())
        if first_device:
            declared = document["volumes"][f"{H051_POOL}-1-work"]
            declared["driver_opts"]["device"] = first_device
        self._rendered = json.dumps(document)

    async def _converge_lab_host_table(
        self, request: ModelDeployRunnersRequest, timeout: int
    ) -> ModelRunnerLabHostTableResult:
        return ModelRunnerLabHostTableResult(success=True)

    async def _remote(self, host: str, command: str, timeout: int) -> str:
        if "df -Pk" in command:
            return roomy_volumes(command)
        if "compose" in command and "config" in command:
            return self._rendered
        if " install " in f" {command} ":
            tokens = shlex.split(command.split("; ")[-1])
            owner = int(tokens[tokens.index("-o") + 1])
            self.dirs[tokens[-1]] = (owner, tokens[tokens.index("-m") + 1])
            return ""
        match = re.search(r"stat -c '%F:%u:%a' -- (\S+)", command)
        assert match is not None, command
        owner, mode = self.dirs[shlex.split(match.group(1))[0]]
        return f"directory:{owner}:{mode}\n"


def _h051_deploy() -> ModelDeployRunnersRequest:
    return ModelDeployRunnersRequest(
        host="h051",
        host_dir="/srv/runners",
        compose_file=str(H051_COMPOSE),
        prefix=H051_POOL,
        count=16,
        secondary=True,
        fleet_config=str(ROOT / "config/runner_fleet.yaml"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("device", "refusal"),
    [
        ("runners/work", "cannot resolve TMPDIR binds"),
        ("/srv/system-drive/work", "RUNNER-VOLUME"),
    ],
)
async def test_the_deploy_preparation_refuses_a_backing_folder_it_may_not_make(
    device: str, refusal: str
) -> None:
    handler = _FakeHost(first_device=device)
    result = await handler.handle(_h051_deploy())

    assert result.success is False
    assert refusal in (result.error_message or "")
    assert handler.dirs == {}


@pytest.mark.asyncio
async def test_the_deploy_preparation_creates_every_backing_folder_runner_owned() -> (
    None
):
    handler = _FakeHost()
    result = await handler.handle(_h051_deploy())

    assert result.success is True, result.error_message
    for number in range(1, 17):
        assert handler.dirs[f"{H051_ROOT}/{number}/work"] == (1001, "755")
        assert f"{H051_ROOT}/{number}/toolcache" not in handler.dirs
