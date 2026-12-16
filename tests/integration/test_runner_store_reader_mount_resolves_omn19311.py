# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19311: the host paths a pool compose mounts resolve to real files after the installer's shell export.

Runs the policy's real ``compose_env_prefix`` in bash against a host home laid out the way the installer leaves it
(store reader, runner-readable bootstrap copy, lab host table), then resolves every ``${VAR:?...}`` mount source of
every pool compose that mounts the table through that environment, and checks each lands on an existing file.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
POLICY = ModelRunnerLabHostTablePolicy()
COMPOSES = sorted(
    path
    for path in (ROOT / "docker").glob("docker-compose.runners-*.yml")
    if POLICY.env_key in path.read_text(encoding="utf-8")
)
SOURCE_KEYS = (POLICY.env_key, POLICY.reader_env_key, POLICY.bootstrap_env_key)


def _host_home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    for relative in (
        POLICY.copy_home_relative,
        POLICY.bootstrap_copy_home_relative,
    ):
        target = home / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x\n", encoding="utf-8")
    return home


def _exported(home: Path) -> dict[str, str]:
    done = subprocess.run(
        [
            "bash",
            "-c",
            POLICY.compose_env_prefix()
            + " ".join(f'echo {key}="${key}";' for key in SOURCE_KEYS),
        ],
        env={**os.environ, "HOME": str(home)},
        capture_output=True,
        check=True,
        text=True,
    )
    return dict(line.split("=", 1) for line in done.stdout.splitlines())


def test_the_installer_export_names_the_copies_it_leaves_on_the_host(
    tmp_path: Path,
) -> None:
    home = _host_home(tmp_path)
    exported = _exported(home)
    assert exported[POLICY.env_key] == str(home / POLICY.copy_home_relative)
    assert exported[POLICY.bootstrap_env_key] == str(
        home / POLICY.bootstrap_copy_home_relative
    )
    assert exported[POLICY.reader_env_key] == str(
        home / POLICY.store_reader_home_relative
    )


@pytest.mark.parametrize("compose", COMPOSES, ids=lambda path: path.name)
def test_every_store_mount_source_of_a_pool_resolves_to_the_exported_host_path(
    compose: Path, tmp_path: Path
) -> None:
    home = _host_home(tmp_path)
    reader = home / POLICY.store_reader_home_relative
    reader.parent.mkdir(parents=True, exist_ok=True)
    reader.write_text("", encoding="utf-8")
    exported = _exported(home)
    document = yaml.safe_load(compose.read_text(encoding="utf-8"))
    resolved = []
    for anchor in ("x-store-reader", "x-store-bootstrap"):
        match = re.fullmatch(r"\$\{(\w+):\?.*\}", document[anchor]["source"])
        assert match is not None, document[anchor]["source"]
        resolved.append(Path(exported[match.group(1)]))
    assert all(path.is_file() for path in resolved)
    assert len(set(resolved)) == 2
