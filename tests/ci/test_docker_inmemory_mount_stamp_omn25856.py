# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The docker tests' inmemory config mount passes the boot guard (OMN-25856).

``tests/integration/docker`` runs on no pull request, so a guard change that
refuses the mount showed only in the nightly run. This runs the real guard over
the files the mount leaves in the container, with no Docker daemon.
"""

from __future__ import annotations

import hashlib
import shutil
from itertools import pairwise
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_contracts_revision_guard import (
    refuse_mismatched_contracts,
)
from tests.integration.docker.conftest import PROJECT_ROOT, inmemory_mount_args

pytestmark = pytest.mark.unit


def _image_stamp(runtime_dir: Path) -> list[str]:
    """The Dockerfile's two ``sha256sum`` passes: one file, two lines."""
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(runtime_dir).as_posix()}"
        for p in sorted(runtime_dir.rglob("*"))
        if p.is_file()
    ]
    return lines + lines


def test_the_inmemory_mount_boots_past_the_contracts_guard(tmp_path: Path) -> None:
    container = tmp_path / "container"
    shutil.copytree(PROJECT_ROOT / "contracts" / "runtime", container)
    host_dir = tmp_path / "host"
    host_dir.mkdir()

    args = inmemory_mount_args(_image_stamp(container), host_dir)

    pairs = list(pairwise(args))
    mounts = dict(reversed(spec.split(":")[:2]) for flag, spec in pairs if flag == "-v")
    env = dict(spec.split("=", 1) for flag, spec in pairs if flag == "-e")
    shutil.copy(
        mounts["/app/contracts/runtime/runtime_config.yaml"],
        container / "runtime_config.yaml",
    )
    boot_env = {
        "ONEX_CONTRACTS_STAMP_PATH": mounts[env["ONEX_CONTRACTS_STAMP_PATH"]],
        "ONEX_RUNTIME_CONTRACTS_DIR": str(container),
    }
    assert refuse_mismatched_contracts(boot_env) == 0
