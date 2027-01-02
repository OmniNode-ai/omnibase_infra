# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-28167: a change of a runner's declared label set keeps its cached registration.

The roll runs through ``handle`` and its probe script runs in a real shell with real ``jq``; only ``docker``
is a stand-in over a directory that plays the runner's credential volume. The recreated runner is the credential
cache restore of ``docker/runners/entrypoint.sh``, run in a real shell. The credential files hold no secret.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_image_roll_result import (
    ModelRunnerImageRollResult,
)
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / "config/runner_fleet.yaml"
ENTRYPOINT = ROOT / "docker/runners/entrypoint.sh"
_ROW = next(
    row
    for row in load_runner_fleet_config(FLEET).hosts
    if row.compose_service_prefix is not None
)
NO_HANDLE = b""
RUNNER = f"{_ROW.runner_name_prefix}-1"
SERVICE = f"{_ROW.compose_service_prefix}-1"
ORG_URL = "https://github.com/example-org"
OLD_LABELS = "self-hosted,linux"
NEW_LABELS = "self-hosted,linux,added-label"
OLD_KEY = hashlib.sha256(f"{OLD_LABELS}:{ORG_URL}".encode()).hexdigest()
NEW_KEY = hashlib.sha256(f"{NEW_LABELS}:{ORG_URL}".encode()).hexdigest()

_DOCKER = r"""#!/usr/bin/env bash
set -eu
in_volume() { local a; for a in "$@"; do printf '%s\0' "${a//\/opt\/runner\/.runner-creds/$FAKE_ROOT/volume}"; done; }
case "$1" in
  compose) cat "$FAKE_ROOT/config.json" ;;
  inspect)
    case "$5" in
      *Mounts*) echo 'creds-1 /opt/runner/.runner-creds' ;;
      *State.Status*) printf '%s\n' "$FAKE_STATE" ;;
      *) echo sha256:image ;;
    esac ;;
  exec)
    shift 2
    mapfile -d '' argv < <(in_volume "$@"); "${argv[@]}" ;;
  run)
    entry="$4" mount="$6"; shift 7
    case "$mount" in *:ro) printf 'ro\n' >> "$FAKE_ROOT/mounts" ;; *) printf 'rw\n' >> "$FAKE_ROOT/mounts" ;; esac
    FAKE_CREDS=/data
    argv=(); for a in "$entry" "$@"; do argv+=("${a//\/data/$FAKE_ROOT/volume}"); done
    "${argv[@]}" ;;
  *) exit 2 ;;
esac
"""


def _entry(
    volume: Path, key: str, *, name: str = RUNNER, org: str = ORG_URL, mark: str = "a"
) -> Path:
    entry = volume / key
    entry.mkdir(parents=True)
    # The runner writes .runner with a byte order mark.
    (entry / ".runner").write_text(
        "\ufeff" + json.dumps({"agentName": name, "gitHubUrl": org}), encoding="utf-8"
    )
    (entry / ".credentials").write_text(mark)
    return entry


class _ShellHost(HandlerRunnerImageRoll):
    def __init__(self, root: Path, state: str) -> None:
        super().__init__()
        self.root = root
        self.state = state

    def _compose_env(
        self, request: ModelRunnerImageRollRequest, *, signing_key: bool = True
    ) -> str:
        return ""

    async def _remote(
        self,
        host: str,
        script: str,
        *,
        stdin: bytes | None = None,
        timeout: int = 30,
    ) -> tuple[int, str]:
        env = {
            "HOME": str(self.root / "home"),
            "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "FAKE_ROOT": str(self.root),
            "FAKE_STATE": self.state,
        }
        done = subprocess.run(
            ["bash", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return done.returncode, done.stdout


def _host_and_request(
    tmp_path: Path, state: str, listed: tuple[str, ...], *, dry_run: bool = True
) -> tuple[_ShellHost, ModelRunnerImageRollRequest]:
    (tmp_path / "home/.omnibase/runners/docker").mkdir(parents=True)
    (tmp_path / "bin").mkdir()
    docker = tmp_path / "bin/docker"
    docker.write_text(_DOCKER)
    docker.chmod(0o755)
    environment = {"RUNNER_LABELS": NEW_LABELS, "GITHUB_ORG_URL": ORG_URL}
    (tmp_path / "config.json").write_text(
        json.dumps({"services": {SERVICE: {"environment": environment}}})
    )
    runner = {
        "name": RUNNER,
        "status": "online",
        "busy": False,
        "labels": [{"name": label} for label in listed],
    }
    snapshot = tmp_path / "registry.json"
    snapshot.write_text(json.dumps([{"total_count": 1, "runners": [runner]}]))
    request = ModelRunnerImageRollRequest.model_validate(
        {
            "host": _ROW.host,
            "prefix": _ROW.runner_name_prefix,
            "repo_root": ROOT,
            "fleet_config": FLEET,
            "only": RUNNER,
            "registry_snapshot": str(snapshot),
            "dry_run": dry_run,
        }
    )
    return _ShellHost(tmp_path, state), request


def _roll(
    tmp_path: Path, state: str, listed: tuple[str, ...]
) -> ModelRunnerImageRollResult:
    host, request = _host_and_request(tmp_path, state, listed)
    return asyncio.run(host.handle(request))


@pytest.mark.parametrize("state", ["running", "exited"])
def test_label_change_rolls_on_the_cached_registration(
    tmp_path: Path, state: str
) -> None:
    _entry(tmp_path / "volume", OLD_KEY)

    result = _roll(tmp_path, state, ("self-hosted", "Linux"))

    assert result.success, result.error_message
    assert result.planned == (RUNNER,)
    assert result.labels_unlisted == (f"{RUNNER}=added-label",)


def test_listed_labels_that_already_match_are_not_reported(tmp_path: Path) -> None:
    _entry(tmp_path / "volume", OLD_KEY)

    result = _roll(tmp_path, "running", ("self-hosted", "Linux", "added-label"))

    assert result.success, result.error_message
    assert result.labels_unlisted == ()


@pytest.mark.parametrize("state", ["running", "exited"])
@pytest.mark.parametrize(
    "other",
    [None, {"name": f"{RUNNER}0"}, {"org": "https://github.com/another-org"}],
    ids=["no-entry", "another-runner", "another-org"],
)
def test_label_change_without_this_runners_registration_refuses(
    tmp_path: Path, state: str, other: dict[str, str] | None
) -> None:
    (tmp_path / "volume").mkdir()
    if other is not None:
        _entry(tmp_path / "volume", OLD_KEY, **other)

    result = _roll(tmp_path, state, ("self-hosted",))

    assert result.success is False
    assert result.error_message is not None
    assert "--token-file" in result.error_message


def _restore(tmp_path: Path, token: str) -> tuple[int, str]:
    """Run the entrypoint's own credential-cache functions against ``tmp_path``."""
    source = ENTRYPOINT.read_text()
    helpers = source[
        source.index("# Credential cache helpers") : source.index("_save_creds() {")
    ]
    home = tmp_path / "runner-home"
    home.mkdir()
    done = subprocess.run(
        [
            "bash",
            "-c",
            "set -euo pipefail\nchown() { :; }\n" + helpers + "\n_restore_cached_creds",
        ],
        env={
            "PATH": os.environ["PATH"],
            "CRED_CACHE_DIR": str(tmp_path / "volume"),
            "RUNNER_HOME": str(home),
            "RUNNER_NAME": RUNNER,
            "GITHUB_ORG_URL": ORG_URL,
            "RUNNER_LABELS": NEW_LABELS,
            "RUNNER_TOKEN": token,
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    credentials = home / ".credentials"
    return done.returncode, credentials.read_text() if credentials.exists() else ""


class _Recreating(_ShellHost):
    """The roll's host effects around the cache: the recreated runner is the entrypoint's own restore."""

    def __init__(
        self, root: Path, state: str, *, recreates: bool = True, online: bool = True
    ) -> None:
        super().__init__(root, state)
        self.recreates = recreates
        self.online = online
        self.restored: tuple[int, str] | None = None

    async def _prepare_image(
        self, request: ModelRunnerImageRollRequest, image_tag: str
    ) -> str:
        return "sha256:new"

    async def _idle_container(
        self, request: ModelRunnerImageRollRequest, name: str, org: str
    ) -> tuple[str, str] | None:
        return ("a" * 64, "sha256:old")

    async def _recreate(
        self,
        request: ModelRunnerImageRollRequest,
        name: str,
        previous_id: str,
        token: bytes,
        image_tag: str,
        token_vars: tuple[str, ...],
        *,
        stopped: bool = False,
    ) -> bool:
        if self.recreates:
            self.restored = _restore(self.root, "")
        return self.recreates

    async def _wait_online(
        self,
        request: ModelRunnerImageRollRequest,
        name: str,
        previous_id: str,
        image: str,
        org: str,
    ) -> bool:
        return self.online

    async def _remove_set_aside(
        self, request: ModelRunnerImageRollRequest, name: str, previous_id: str
    ) -> None:
        return None

    @staticmethod
    async def _retry_pause() -> None:
        return None


def _restore(root: Path, token: str) -> tuple[int, str]:
    """Run the entrypoint's own credential-cache restore against the volume under ``root``."""
    source = ENTRYPOINT.read_text()
    helpers = source[
        source.index("# Credential cache helpers") : source.index("_save_creds() {")
    ]
    home = root / "runner-home"
    home.mkdir()
    done = subprocess.run(
        [
            "bash",
            "-c",
            "set -euo pipefail\nchown() { :; }\n" + helpers + "\n_restore_cached_creds",
        ],
        env={
            "PATH": os.environ["PATH"],
            "CRED_CACHE_DIR": str(root / "volume"),
            "RUNNER_HOME": str(home),
            "RUNNER_LABELS": NEW_LABELS,
            "GITHUB_ORG_URL": ORG_URL,
            "RUNNER_TOKEN": token,
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    credentials = home / ".credentials"
    return done.returncode, credentials.read_text() if credentials.exists() else ""


def _run_roll(
    tmp_path: Path, state: str, *, recreates: bool = True, online: bool = True
) -> tuple[_Recreating, ModelRunnerImageRollResult]:
    _, request = _host_and_request(tmp_path, state, ("self-hosted",), dry_run=False)
    host = _Recreating(tmp_path, state, recreates=recreates, online=online)
    result = asyncio.run(
        host._roll(
            request,
            targets=(RUNNER,),
            image_tag="runner:new",
            token=NO_HANDLE,
            org="example-org",
            token_vars=(),
            relabelled=frozenset({RUNNER}),
        )
    )
    return host, result


@pytest.mark.parametrize("state", ["running", "exited"])
def test_recreate_restores_the_newest_registration_and_leaves_no_copy(
    tmp_path: Path, state: str
) -> None:
    older = _entry(tmp_path / "volume", "0" * 64, mark="older")
    newer = _entry(tmp_path / "volume", OLD_KEY, mark="newer")
    os.utime(older / ".credentials", (1_000, 1_000))
    os.utime(newer / ".credentials", (2_000, 2_000))

    host, result = _run_roll(tmp_path, state)

    assert result.success, result.error_message
    assert host.restored == (0, "newer")
    # A later recreate with a token must still register under the declared labels.
    assert not (tmp_path / "volume" / NEW_KEY).exists()


def test_without_the_copy_the_entrypoint_restores_nothing(tmp_path: Path) -> None:
    """The known bad start: the entry is filed under the earlier label set's key."""
    _entry(tmp_path / "volume", OLD_KEY)

    code, restored = _restore(tmp_path, "")

    assert code != 0
    assert restored == ""


@pytest.mark.parametrize("state", ["running", "exited"])
def test_a_failed_copy_stops_the_roll_before_the_recreate(
    tmp_path: Path, state: str
) -> None:
    """The known bad copy: every ``cp`` fails, as on a full credential volume."""
    _entry(tmp_path / "volume", OLD_KEY)
    _, request = _host_and_request(tmp_path, state, ("self-hosted",), dry_run=False)
    cp = tmp_path / "bin/cp"
    cp.write_text("#!/bin/sh\necho 'cp: No space left on device' >&2\nexit 1\n")
    cp.chmod(0o755)
    host = _Recreating(tmp_path, state)

    result = asyncio.run(
        host._roll(
            request,
            targets=(RUNNER,),
            image_tag="runner:new",
            token=NO_HANDLE,
            org="example-org",
            token_vars=(),
            relabelled=frozenset({RUNNER}),
        )
    )

    assert result.success is False
    assert result.error_message is not None
    assert "could not keep the cached registration" in result.error_message
    assert host.restored is None
    assert not (tmp_path / "volume" / NEW_KEY).exists()


def test_a_runner_not_recreated_keeps_no_copy(tmp_path: Path) -> None:
    _entry(tmp_path / "volume", OLD_KEY)

    _, result = _run_roll(tmp_path, "running", recreates=False)

    assert result.success is False
    assert not (tmp_path / "volume" / NEW_KEY).exists()


def test_a_runner_not_read_back_online_keeps_its_copy(tmp_path: Path) -> None:
    _entry(tmp_path / "volume", OLD_KEY)

    _, result = _run_roll(tmp_path, "running", online=False)

    assert result.success is False
    assert (tmp_path / "volume" / NEW_KEY / ".credentials").is_file()
    # The next roll still reads it as a registration kept across a label change.
    (tmp_path / "second").mkdir()
    host, request = _host_and_request(tmp_path / "second", "running", ("self-hosted",))
    host.root = tmp_path
    relabelled = asyncio.run(host._require_cached_credentials(request, (RUNNER,), ()))
    assert tuple(relabelled) == (RUNNER,)


def test_the_dry_run_writes_nothing(tmp_path: Path) -> None:
    _entry(tmp_path / "volume", OLD_KEY)

    _roll(tmp_path, "exited", ("self-hosted",))

    assert [path.name for path in (tmp_path / "volume").iterdir()] == [OLD_KEY]
    assert set((tmp_path / "mounts").read_text().split()) == {"ro"}
