# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26460: every node-exclusion profile names a lane some runtime declares.

A profile no runtime's lane selects is a list nothing reads. The loader admits a
profile of any registered lane, so each profile also names the deployment files of
this repository that set ``ONEX_RUNTIME_LANE`` to a lane of that profile
(``declared_by``), and each named file is read.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from omnibase_infra.models.runtime.model_runtime_lane_node_exclusion import (
    ModelRuntimeLaneNodeExclusion,
    lane_profile,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
CONTRACT = ModelRuntimeLaneNodeExclusion.declaration_path(REPO_ROOT / "contracts")
LANE_LINE = re.compile(
    r"""^\s*ONEX_RUNTIME_LANE:\s*["']?([a-z0-9-]+)["']?\s*(?:#.*)?$""", re.MULTILINE
)


def undeclared_profiles(declaration: ModelRuntimeLaneNodeExclusion) -> list[str]:
    """One message per profile nothing declares, and per named file that does not."""
    problems: list[str] = []
    for profile, entry in declaration.profiles.items():
        if not entry.declared_by:
            problems.append(f"profile {profile}: no runtime declares its lane")
        for source in entry.declared_by:
            path = REPO_ROOT / source
            text = path.read_text(encoding="utf-8") if path.is_file() else ""
            if profile not in {lane_profile(lane) for lane in LANE_LINE.findall(text)}:
                problems.append(f"profile {profile}: {source} does not declare it")
    return problems


def _with_profile(
    name: str, entry: dict[str, list[str]]
) -> ModelRuntimeLaneNodeExclusion:
    data = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    data["profiles"][name] = entry
    return ModelRuntimeLaneNodeExclusion.model_validate(data)


def test_every_shipped_profile_names_a_declared_lane() -> None:
    declaration = ModelRuntimeLaneNodeExclusion.load(CONTRACT)
    assert declaration.profiles
    assert undeclared_profiles(declaration) == []


def test_profile_of_a_registered_but_undeclared_lane_is_reported() -> None:
    declaration = _with_profile("onex-prod", {})
    assert undeclared_profiles(declaration) == [
        "profile onex-prod: no runtime declares its lane"
    ]


@pytest.mark.parametrize(
    "source", ["docker/docker-compose.judge.yml", "docker/no-such-file.yml"]
)
def test_named_file_that_does_not_declare_the_lane_is_reported(source: str) -> None:
    declaration = _with_profile("dev", {"declared_by": [source]})
    assert undeclared_profiles(declaration) == [
        f"profile dev: {source} does not declare it"
    ]
