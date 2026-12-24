# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28212: the mirror refresh mirrors the list file plus the host's own names.

This repository is public, so a repository that may not be named in it is named
in the host's ``OMNI_GIT_MIRROR_EXTRA_REPOS`` value instead. These tests run the
real script with a stub ``git`` that records every clone it is asked for.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

RUNNERS = Path(__file__).resolve().parents[2] / "docker" / "runners"
SCRIPT_NAME = "git-mirror-refresh.sh"
LIST_NAME = "git-mirror-repos.txt"
ENV_NAME = "OMNI_GIT_MIRROR_EXTRA_REPOS"

_GIT_STUB = """#!/usr/bin/env bash
if [[ "$1" == "clone" ]]; then
    echo "$3" >>"${GIT_STUB_LOG}"
    mkdir -p "$4"
fi
"""


def _run(tmp_path: Path, script: Path, extra: str | None) -> tuple[int, list[str]]:
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    stub = stub_dir / "git"
    stub.write_text(_GIT_STUB, encoding="utf-8")
    stub.chmod(0o755)
    log = tmp_path / "clones.log"
    env = {k: v for k, v in os.environ.items() if k != ENV_NAME}
    env.update(
        PATH=f"{stub_dir}{os.pathsep}{env['PATH']}",
        GIT_STUB_LOG=str(log),
        OMNI_GIT_MIRROR_ROOT=str(tmp_path / "mirrors"),
        OMNI_GIT_MIRROR_ORG="example-org",
    )
    if extra is not None:
        env[ENV_NAME] = extra
    result = subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, check=False
    )
    urls = log.read_text(encoding="utf-8").split() if log.exists() else []
    return result.returncode, [u.rsplit("/", 1)[1].removesuffix(".git") for u in urls]


def _listed() -> list[str]:
    return (RUNNERS / LIST_NAME).read_text(encoding="utf-8").split()


def test_host_named_repositories_are_mirrored_after_the_list(tmp_path: Path) -> None:
    rc, cloned = _run(tmp_path, RUNNERS / SCRIPT_NAME, "host_only_a host_only_b")

    assert rc == 0
    assert cloned == [*_listed(), "host_only_a", "host_only_b"]


@pytest.mark.parametrize("extra", [None, ""])
def test_without_a_host_value_only_the_list_is_mirrored(
    tmp_path: Path, extra: str | None
) -> None:
    rc, cloned = _run(tmp_path, RUNNERS / SCRIPT_NAME, extra)

    assert rc == 0
    assert cloned == _listed()
    assert "omnibase_infra" in cloned


def test_a_missing_list_file_fails_the_run(tmp_path: Path) -> None:
    """A host that received the script without its list must not read as healthy."""
    script = Path(shutil.copy(RUNNERS / SCRIPT_NAME, tmp_path / SCRIPT_NAME))

    rc, cloned = _run(tmp_path, script, "host_only_a")

    assert rc != 0
    assert cloned == []


def test_the_deploy_script_carries_the_list_beside_the_script() -> None:
    deploy = RUNNERS.parents[1] / "scripts" / "deploy-runners.sh"

    assert f'"docker/runners/{LIST_NAME}"' in deploy.read_text(encoding="utf-8")
