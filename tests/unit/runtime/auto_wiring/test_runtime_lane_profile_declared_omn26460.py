# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26460: every node-exclusion profile names a lane some runtime declares.

A profile no runtime's lane selects is a list nothing reads. Each profile states
the deployment files that declare its lane (``declared_by``). A file of this
repository is read and must set ``ONEX_RUNTIME_LANE`` to that lane. A file of
another repository (``<repo>:<path>``) is absent in CI and is taken as stated.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from omnibase_infra.models.runtime.model_runtime_lane_node_exclusion import (
    ModelRuntimeLaneNodeExclusion,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
CONTRACT = ModelRuntimeLaneNodeExclusion.declaration_path(REPO_ROOT / "contracts")


def _raw() -> dict[str, object]:
    data = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _profiles(data: dict[str, object]) -> dict[str, dict[str, object]]:
    profiles = data["profiles"]
    assert isinstance(profiles, dict)
    return profiles


def _sets_lane(path: Path, lane: str) -> bool:
    pattern = rf"""^\s*ONEX_RUNTIME_LANE:\s*["']?{re.escape(lane)}["']?\s*(#.*)?$"""
    return path.is_file() and bool(
        re.search(pattern, path.read_text(encoding="utf-8"), re.MULTILINE)
    )


def undeclared_profiles(
    declaration: ModelRuntimeLaneNodeExclusion, repo_root: Path
) -> list[str]:
    """One message per profile nothing declares, and per local source that lies."""
    problems: list[str] = []
    for profile, entry in declaration.profiles.items():
        if not entry.declared_by:
            problems.append(f"profile {profile}: no runtime declares its lane")
        problems.extend(
            f"profile {profile}: {item.source} does not set "
            f"ONEX_RUNTIME_LANE to {item.lane}"
            for item in entry.declared_by
            if ":" not in item.source
            and not _sets_lane(repo_root / item.source, item.lane)
        )
    return problems


def test_every_shipped_profile_names_a_declared_lane() -> None:
    declaration = ModelRuntimeLaneNodeExclusion.load(CONTRACT)
    assert declaration.profiles
    assert undeclared_profiles(declaration, REPO_ROOT) == []


def test_profile_of_a_registered_but_undeclared_lane_is_reported() -> None:
    """The loader admits any registered lane, so this check is what refuses it."""
    data = _raw()
    _profiles(data)["judge"] = {"excluded_contracts": ["some_node"]}
    declaration = ModelRuntimeLaneNodeExclusion.model_validate(data)
    assert undeclared_profiles(declaration, REPO_ROOT) == [
        "profile judge: no runtime declares its lane"
    ]


def test_local_source_that_does_not_set_the_lane_is_reported() -> None:
    data = _raw()
    source = "docker/docker-compose.judge.yml"
    _profiles(data)["dev"]["declared_by"] = [{"lane": "compose-dev", "source": source}]
    declaration = ModelRuntimeLaneNodeExclusion.model_validate(data)
    assert undeclared_profiles(declaration, REPO_ROOT) == [
        f"profile dev: {source} does not set ONEX_RUNTIME_LANE to compose-dev"
    ]


def test_declaring_lane_of_another_profile_is_refused() -> None:
    data = _raw()
    _profiles(data)["dev"]["declared_by"] = [
        {"lane": "onex-lab", "source": "docker/docker-compose.dev-lane.yml"}
    ]
    with pytest.raises(ValidationError, match="not registered lanes of that profile"):
        ModelRuntimeLaneNodeExclusion.model_validate(data)
