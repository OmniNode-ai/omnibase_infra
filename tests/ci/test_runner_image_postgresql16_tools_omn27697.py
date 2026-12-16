# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Rollout gate: the runner image must ship the PostgreSQL 16 server tools (OMN-27697).

The shared CI runners have no sudo (the sudoers rule grants one confined
``rm -rf`` and nothing else) and the rootless PGDG download in the receipt
gate's ``pg_tools`` step fails there, so ``repo-evidence / dod-verify`` died at
"Provide the PostgreSQL 16 server tools". The step needs ``initdb`` and
``pg_ctl`` as well as the client tools, so the server package is required.

Two halves, as for the Playwright libraries (OMN-19206): the Dockerfile must
install the package from the PGDG source with a verified key, and the image
build smoke must run every tool inside the image it just built.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_DOCKERFILE = REPO_ROOT / "docker" / "runners" / "Dockerfile"
BUILD_SMOKE_WORKFLOW = (
    REPO_ROOT / ".github" / "workflows" / "runner-image-build-smoke.yml"
)

PG16_BIN = "/usr/lib/postgresql/16/bin"
PG16_TOOLS: tuple[str, ...] = ("initdb", "pg_ctl", "psql", "pg_dump", "pg_restore")
# sha256 of the PGDG archive key ACCC4CF8.asc, the value receipt-gate.yml pins.
PGDG_KEY_SHA256 = "0144068502a1eddd2a0280ede10ef607d1ec592ce819940991203941564e8e76"


def _dockerfile_code() -> str:
    source = RUNNER_DOCKERFILE.read_text(encoding="utf-8")
    code = "\n".join(
        line for line in source.splitlines() if not line.lstrip().startswith("#")
    )
    return code.replace("\\\n", " ")


def _pg16_run_layer() -> str:
    layer = next(
        (
            line
            for line in _dockerfile_code().splitlines()
            if line.startswith("RUN") and "postgresql-16" in line
        ),
        None,
    )
    assert layer is not None, (
        "runner Dockerfile must install postgresql-16 in a RUN layer: the "
        "fleet has no sudo, so the receipt gate's pg_tools step cannot "
        "install it itself (OMN-27697)"
    )
    return layer


def test_dockerfile_installs_postgresql16_server_package() -> None:
    layer = _pg16_run_layer()
    assert "apt-get install" in layer
    assert "--no-install-recommends" in layer


def test_dockerfile_uses_pgdg_jammy_source_with_pinned_key() -> None:
    layer = _pg16_run_layer()
    assert "jammy-pgdg" in layer or "-pgdg" in layer
    assert "apt.postgresql.org/pub/repos/apt" in layer
    assert "ACCC4CF8.asc" in layer
    assert PGDG_KEY_SHA256 in layer
    assert "sha256sum" in layer, "the key must be verified against its pinned sha256"
    assert "omni-curl" in layer, "the key fetch must use the bounded-retry helper"


def test_dockerfile_postgresql16_layer_follows_the_omni_curl_copy() -> None:
    """The layer calls omni-curl, so it must come after the COPY that installs it.

    The first build of this layer placed it before ``COPY omni-curl`` and the
    multi-arch smoke died with ``omni-curl: not found`` (OMN-27697).
    """
    lines = _dockerfile_code().splitlines()
    copy_at = next(
        (
            i
            for i, line in enumerate(lines)
            if line.startswith("COPY omni-curl /usr/local/bin/omni-curl")
        ),
        None,
    )
    layer_at = next(
        (
            i
            for i, line in enumerate(lines)
            if line.startswith("RUN") and "postgresql-16" in line
        ),
        None,
    )
    assert copy_at is not None, "runner Dockerfile must COPY omni-curl"
    assert layer_at is not None, "runner Dockerfile must install postgresql-16"
    assert copy_at < layer_at, (
        "the postgresql-16 layer calls omni-curl, so it must follow the "
        "COPY omni-curl line (OMN-27697)"
    )


def test_dockerfile_postgresql16_layer_does_not_autostart_a_server() -> None:
    layer = _pg16_run_layer()
    assert "create_main_cluster" in layer or "policy-rc.d" in layer, (
        "installing postgresql-16 must not create or start a server cluster"
    )


def test_dockerfile_postgresql16_layer_removes_apt_lists() -> None:
    assert "rm -rf /var/lib/apt/lists/*" in _pg16_run_layer()


def _build_smoke_step_scripts() -> list[str]:
    workflow = yaml.safe_load(BUILD_SMOKE_WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["runner-image-build-smoke"]["steps"]
    return [str(step.get("run", "")) for step in steps]


def test_build_smoke_runs_every_pg16_tool_inside_the_built_image() -> None:
    step = next(
        (
            script
            for script in _build_smoke_step_scripts()
            if PG16_BIN in script and "docker run --rm" in script
        ),
        None,
    )
    assert step is not None, (
        "runner-image-build-smoke must run the PostgreSQL 16 tools inside the "
        "image it built, so an image lacking pg_dump 16 fails the build (OMN-27697)"
    )
    missing = [tool for tool in PG16_TOOLS if tool not in step]
    assert not missing, f"the build smoke does not check {missing} (OMN-27697)"
    assert "--version" in step
    assert re.search(r"\b16\b", step), "the smoke must require major version 16"
