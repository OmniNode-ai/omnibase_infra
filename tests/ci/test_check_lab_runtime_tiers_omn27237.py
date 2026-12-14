# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27237: the lab runtime tier check passes the real tree and refuses each break.

Negative controls: each test breaks one fact in a copy of the files and the check
must name it; the real tree is the positive control.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from omnibase_infra.validation.checker_lab_runtime_tiers import main, violations

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    for rel in (
        "config/lab/lab-stable-pin.yaml",
        "scripts/trigger_rebuild_on_merge.py",
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, tmp_path / rel)
    shutil.copytree(
        REPO / "scripts/deploy-agent/deploy_agent",
        tmp_path / "scripts/deploy-agent/deploy_agent",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copytree(
        REPO / "scripts/deploy-agent/deploy",
        tmp_path / "scripts/deploy-agent/deploy",
    )
    return tmp_path


def test_real_tree_passes() -> None:
    assert violations(REPO) == []
    assert main([str(REPO)]) == 0


def test_copied_tree_passes(tree: Path) -> None:
    assert violations(tree) == []


def test_a_tag_in_the_pin_is_refused(tree: Path) -> None:
    pin = tree / "config/lab/lab-stable-pin.yaml"
    pin.write_text(pin.read_text().replace("sha256:", "latest-", 1))
    assert any("pin record" in v for v in violations(tree))
    assert main([str(tree)]) == 1


def test_a_dev_lane_merge_mapping_is_refused(tree: Path) -> None:
    trig = tree / "scripts/trigger_rebuild_on_merge.py"
    trig.write_text(
        trig.read_text().replace(
            '_BASE_BRANCH_LANES["dev"] = _BASE_BRANCH_LANES["main"]',
            '_BASE_BRANCH_LANES["dev"] = "dev"',
        )
    )
    assert any("maps to the dev lane" in v for v in violations(tree))


def test_a_follow_setting_in_the_agent_unit_is_refused(tree: Path) -> None:
    unit = next((tree / "scripts/deploy-agent/deploy").rglob("*.service"))
    unit.write_text(
        unit.read_text() + "\nEnvironment=DEPLOY_AGENT_FOLLOW_STABILITY=1\n"
    )
    assert any("DEPLOY_AGENT_FOLLOW_STABILITY" in v for v in violations(tree))
