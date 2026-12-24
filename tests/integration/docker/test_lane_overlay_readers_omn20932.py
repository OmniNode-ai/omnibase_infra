# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-20932: end-to-end check of the two real lane-overlay readers.

The shell reader (``scripts/runtime_build/compose_files.sh``) and the Python
reader (``omnibase_infra.testing.rsd_postgres_acceptance_plugin``) both resolve
their lane overlay file from ``ONEX_WORKSPACE_CONFIG_ROOT`` (or an explicit
``ONEX_LANE_OVERLAY_DIR``) and refuse, naming both variables, when no overlay
is supplied. These tests exercise the real readers with no mocks or fakes of
the code under test.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from omnibase_infra.models.docker.model_local_env_file import OVERLAY_TEMPLATE
from omnibase_infra.testing.rsd_postgres_acceptance_plugin import load_overlay

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[3]
COMPOSE_FILES_SH = ROOT / "scripts" / "runtime_build" / "compose_files.sh"
_BIFROST_EXAMPLE = ROOT / OVERLAY_TEMPLATE
_JUDGE_COMPOSE = ROOT / "docker" / "docker-compose.judge.yml"
_COMPOSE_PROJECT = f"omnibase-infra-{_JUDGE_COMPOSE.stem.partition('.')[2]}"
_OVERLAY_DIR = Path("config") / "lab" / OVERLAY_TEMPLATE.parent.name
_RSD_OVERLAY_FILENAME = "dev.rsd-postgres-acceptance.yaml"
_RSD_OVERLAY_CONTENT = """\
schema_version: rsd_postgres_acceptance_overlay.v1
lane: dev
locale: lab
rsd_distribution_ref: omninode-rsd/0.1.0
postgres_capability_ref: capability://rsd/postgres/acceptance
"""
_REMOVED_ENV_VARS = frozenset(
    {
        "ONEX_LANE_OVERLAY_DIR",
        "ONEX_WORKSPACE_CONFIG_ROOT",
        "ONEX_LANE_DECLARATION_DIR",
    }
)


def _clean_env(extra: dict[str, str]) -> dict[str, str]:
    base = {
        key: value for key, value in os.environ.items() if key not in _REMOVED_ENV_VARS
    }
    return {**base, **extra}


def _resolve_strict(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    script = (
        f"source {COMPOSE_FILES_SH}; "
        f'resolve_lane_overlay_dir "{_COMPOSE_PROJECT}" || exit $?; '
        'printf "%s\\n" "${ONEX_LANE_OVERLAY_DIR}"'
    )
    return subprocess.run(
        ["bash", "-c", script],
        env=_clean_env(env),
        capture_output=True,
        text=True,
        check=False,
    )


def test_shell_reader_resolves_private_overlay_from_config_root(
    tmp_path: Path,
) -> None:
    config_root = tmp_path
    overlay_dir = config_root / _OVERLAY_DIR
    overlay_dir.mkdir(parents=True)
    (overlay_dir / f"{_COMPOSE_PROJECT}.bifrost.yaml").write_text(
        _BIFROST_EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8"
    )

    result = _resolve_strict({"ONEX_WORKSPACE_CONFIG_ROOT": str(config_root)})

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[0] == str(overlay_dir.resolve())


def test_shell_reader_refuses_without_config_root() -> None:
    result = _resolve_strict({})

    assert result.returncode != 0
    assert "ONEX_LANE_OVERLAY_DIR" in result.stderr
    assert "ONEX_WORKSPACE_CONFIG_ROOT" in result.stderr


def test_python_reader_loads_private_rsd_postgres_acceptance_overlay(
    tmp_path: Path,
) -> None:
    config_root = tmp_path
    overlay_path = config_root / _OVERLAY_DIR / _RSD_OVERLAY_FILENAME
    overlay_path.parent.mkdir(parents=True)
    overlay_path.write_text(_RSD_OVERLAY_CONTENT, encoding="utf-8")

    overlay = load_overlay(overlay_path)

    assert overlay.postgres_capability_ref == "capability://rsd/postgres/acceptance"


def test_python_reader_fixture_refuses_without_any_overlay_path(
    tmp_path: Path,
) -> None:
    test_file = tmp_path / "test_needs_postgres_lifecycle_connection_factory.py"
    test_file.write_text(
        "def test_postgres_lifecycle_connection_factory(\n"
        "    postgres_lifecycle_connection_factory,\n"
        ") -> None:\n"
        "    assert postgres_lifecycle_connection_factory is not None\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "omnibase_infra.testing.rsd_postgres_acceptance_plugin",
            "-p",
            "no:cacheprovider",
            f"--rootdir={tmp_path}",
            "-q",
            str(test_file),
        ],
        cwd=str(tmp_path),
        env=_clean_env({}),
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )

    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "ONEX_LANE_OVERLAY_DIR" in output
    assert "ONEX_WORKSPACE_CONFIG_ROOT" in output
