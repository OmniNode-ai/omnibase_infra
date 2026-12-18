# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Every deploy-agent unit that runs the merge build names the registry push identity (OMN-27641).

The build step reads ``DEPLOY_AGENT_LAB_REGISTRY_PUSH_USER`` and
``DEPLOY_AGENT_LAB_REGISTRY_PUSH_SECRET_KEY`` from its environment. A unit that runs the merge
build (it names ``DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX``) but asks the store for neither pushes
anonymously. The test reads names only; no value is held here.
"""

from __future__ import annotations

import shlex
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_UNIT_DIR = Path(__file__).resolve().parents[3] / "scripts" / "deploy-agent" / "deploy"
_BUILD_MARKER = "DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX"
_PUSH_NAMES = (
    "DEPLOY_AGENT_LAB_REGISTRY_PUSH_USER",
    "DEPLOY_AGENT_LAB_REGISTRY_PUSH_SECRET_KEY",
)


def _build_units() -> list[Path]:
    return sorted(
        unit
        for unit in _UNIT_DIR.glob("*.service")
        if _BUILD_MARKER in unit.read_text(encoding="utf-8")
    )


def _directive(unit: Path, name: str) -> str:
    prefix = f"{name}="
    (value,) = (
        line[len(prefix) :]
        for line in unit.read_text(encoding="utf-8").splitlines()
        if line.startswith(prefix)
    )
    return value


def test_a_merge_build_unit_exists() -> None:
    assert [unit.name for unit in _build_units()] == ["deploy-agent-dev.service"]


@pytest.mark.parametrize("unit", _build_units(), ids=lambda unit: unit.name)
def test_a_merge_build_unit_asks_the_store_for_the_push_identity(unit: Path) -> None:
    words = shlex.split(_directive(unit, "ExecStart").replace("%h", "UNIT_HOME"))
    asked = words[3 : words.index("--")]
    for name in _PUSH_NAMES:
        assert name in asked


@pytest.mark.parametrize("unit", _build_units(), ids=lambda unit: unit.name)
def test_a_merge_build_unit_protects_the_push_identity_from_the_env_store(
    unit: Path,
) -> None:
    lines = [
        line
        for line in unit.read_text(encoding="utf-8").splitlines()
        if line.startswith('Environment="DEPLOY_AGENT_ENV_PROTECTED=')
    ]
    assert len(lines) == 1
    held = (
        lines[0]
        .removeprefix('Environment="DEPLOY_AGENT_ENV_PROTECTED=')
        .removesuffix('"')
        .split()
    )
    for name in _PUSH_NAMES:
        assert name in held
