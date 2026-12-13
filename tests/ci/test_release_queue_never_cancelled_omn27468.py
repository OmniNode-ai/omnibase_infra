# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27468 -- a release run queues behind the running one, never cancelled.

The dev candidate delivery run was cancelled by newer dev pushes at the smoke
step three times in a row. A release workflow's concurrency group is per target
lane and sets ``cancel-in-progress: false``: GitHub then keeps the running run
and holds only the newest pending one, so the candidate that reaches the smoke
step is the newest that has finished building.

Static workflow assertions only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"

RELEASE_WORKFLOWS = [
    "deliver-dev-candidate-to-staging.yml",
    "build-workspace-candidate-runtime.yml",
    "release.yml",
    "release-python-reusable.yml",
    "release-train-nightly.yml",
]


def _load(name: str) -> dict[Any, Any]:
    loaded = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


@pytest.mark.parametrize("name", RELEASE_WORKFLOWS)
def test_release_group_never_cancels_in_progress(name: str) -> None:
    concurrency = _load(name)["concurrency"]
    assert concurrency["cancel-in-progress"] is False, (
        f"{name}: a release run must queue behind the running one, never "
        f"cancel it (got {concurrency!r})"
    )


def test_delivery_group_is_keyed_per_target_lane() -> None:
    group = _load("deliver-dev-candidate-to-staging.yml")["concurrency"]["group"]
    assert "github.ref" in group, group
    assert "pinned_repo" in group, group
