# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19311: a runner container carries the settings store reader and a runner-readable bootstrap identity.

The delegation regression job reads its database login with
``${HOME}/.omnibase/runners/src/.../runtime_host_store_env.py`` and ``${HOME}/.omnibase/.env``. Inside a runner
container ``$HOME`` is the runner user's home, and no pool compose mounted either file, so step 10 failed on
``hp051-omnibase-ci-runner-16`` with "this runner host carries no settings store reader or bootstrap file".
The host bootstrap file is owner-only (0600), so the installer copies its INFISICAL_ lines for the runner user, the
same way it copies the lab host table, and every pool that mounts the table mounts both files read-only.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
    bootstrap_copy_script,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
POLICY = ModelRunnerLabHostTablePolicy()
COMPOSES = sorted(
    path
    for path in (ROOT / "docker").glob("docker-compose.runners-*.yml")
    if "&lab-host-table" in path.read_text(encoding="utf-8")
)
CONTAINER_HOME = "${RUNNER_USER_HOME:-/home/runner}"
BOOTSTRAP_TARGET = f"{CONTAINER_HOME}/.omnibase/.env"
READER_TARGET = f"{CONTAINER_HOME}/{POLICY.store_reader_home_relative}"
SUDO_SHIM = r"""#!/usr/bin/env bash
shift  # -n
cmd="$1"; shift
case "$cmd" in
  install)
    args=()
    while [ "$#" -gt 0 ]; do
      case "$1" in
        -o) echo "owner $2" >> "$SHIM_LOG"; shift 2 ;;
        -g) shift 2 ;;
        *) args+=("$1"); shift ;;
      esac
    done
    exec install "${args[@]}" ;;
  sh) chmod u+w "${@: -1}"; exec sh "$@" ;;
  chown) echo "owner ${1%%:*}" >> "$SHIM_LOG"; exit 0 ;;
  *) exec "$cmd" "$@" ;;
esac
"""


@pytest.mark.parametrize("compose", COMPOSES, ids=lambda path: path.name)
def test_pool_mounts_the_reader_and_the_bootstrap_copy_where_the_job_reads_them(
    compose: Path,
) -> None:
    document = yaml.safe_load(compose.read_text(encoding="utf-8"))
    reader = document["x-store-reader"]
    bootstrap = document["x-store-bootstrap"]
    assert reader["target"] == READER_TARGET
    assert bootstrap["target"] == BOOTSTRAP_TARGET
    assert reader["source"].startswith(f"${{{POLICY.reader_env_key}:?")
    assert bootstrap["source"].startswith(f"${{{POLICY.bootstrap_env_key}:?")
    for mount in (reader, bootstrap):
        assert mount["read_only"] is True
        assert mount["bind"]["create_host_path"] is False


@pytest.mark.parametrize("compose", COMPOSES, ids=lambda path: path.name)
def test_every_service_that_mounts_the_lab_host_table_mounts_both_store_files(
    compose: Path,
) -> None:
    text = compose.read_text(encoding="utf-8")
    table = len(re.findall(r"^\s+- \*lab-host-table\s*$", text, re.M))
    assert table > 0
    assert len(re.findall(r"^\s+- \*store-reader\s*$", text, re.M)) == table
    assert len(re.findall(r"^\s+- \*store-bootstrap\s*$", text, re.M)) == table


def test_the_installer_exports_both_host_paths_beside_the_table() -> None:
    prefix = POLICY.export_prefix()
    assert f"export {POLICY.reader_env_key}=" in prefix
    assert f"export {POLICY.bootstrap_env_key}=" in prefix
    assert POLICY.store_reader_home_relative in prefix
    assert POLICY.bootstrap_copy_home_relative in prefix


def test_deploy_runners_script_exports_the_same_paths_as_the_policy() -> None:
    script = (ROOT / "scripts" / "deploy-runners.sh").read_text(encoding="utf-8")
    assert f"export {POLICY.reader_env_key}=" in script
    assert f"export {POLICY.bootstrap_env_key}=" in script
    assert POLICY.bootstrap_copy_home_relative in script


def _run(script: str, home: Path, shim: Path) -> str:
    done = subprocess.run(
        ["bash", "-c", script],
        env={
            **os.environ,
            "HOME": str(home),
            "PATH": f"{shim.parent}:{os.environ['PATH']}",
            "SHIM_LOG": str(shim.parent / "log"),
        },
        capture_output=True,
        check=True,
    )
    return done.stdout.decode().strip()


@pytest.fixture
def shim(tmp_path: Path) -> Path:
    directory = tmp_path / "shim"
    directory.mkdir()
    sudo = directory / "sudo"
    sudo.write_text(SUDO_SHIM, encoding="utf-8")
    sudo.chmod(0o755)
    (directory / "log").write_text("", encoding="utf-8")
    return sudo


def test_bootstrap_copy_holds_only_the_store_identity_for_the_runner_user(
    tmp_path: Path, shim: Path
) -> None:
    home = tmp_path / "home"
    (home / ".omnibase").mkdir(parents=True)
    source = home / POLICY.bootstrap_home_relative
    source.write_text(
        "INFISICAL_ADDR=http://store.invalid:8880\nINFISICAL_CLIENT_ID=id-1\n"
        "SLACK_CHANNEL_ID=C1\nINFISICAL_CLIENT_SECRET=shh\n",
        encoding="utf-8",
    )
    source.chmod(0o600)

    answer = _run(bootstrap_copy_script(POLICY), home, shim)

    copy = home / POLICY.bootstrap_copy_home_relative
    assert answer == f"COPIED:{copy}"
    assert copy.read_text(encoding="utf-8") == (
        "INFISICAL_ADDR=http://store.invalid:8880\nINFISICAL_CLIENT_ID=id-1\n"
        "INFISICAL_CLIENT_SECRET=shh\n"
    )
    assert stat.S_IMODE(copy.stat().st_mode) == 0o440
    owners = (shim.parent / "log").read_text(encoding="utf-8").split()[1::2]
    assert set(owners) == {str(POLICY.reader_uid)}
    assert stat.S_IMODE(source.stat().st_mode) == 0o600


def test_bootstrap_copy_of_an_absent_host_file_creates_nothing(
    tmp_path: Path, shim: Path
) -> None:
    home = tmp_path / "home"
    home.mkdir()

    answer = _run(bootstrap_copy_script(POLICY), home, shim)

    assert answer.startswith("MISSING:")
    assert not (home / POLICY.bootstrap_copy_home_relative).exists()
