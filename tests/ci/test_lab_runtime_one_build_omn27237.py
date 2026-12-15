# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27237: the tier check refuses split runtime builds and a fixed N-day soak rule.

Known-bad and known-good samples live in ``tests/ci/fixtures/lab_runtime_tiers``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from omnibase_infra.validation.checker_lab_runtime_tiers import (
    digest_violations,
    main,
    soak_violations,
)

REPO = Path(__file__).resolve().parents[2]
SAMPLES = REPO / "tests/ci/fixtures/lab_runtime_tiers"


def _readings(name: str) -> dict[str, str]:
    return json.loads((SAMPLES / name).read_text("utf-8"))


def _tree(tmp_path: Path, sample: str, dest: str) -> Path:
    target = tmp_path / dest
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(SAMPLES / sample, target)
    return tmp_path


def test_one_digest_across_the_three_runtimes_is_admitted() -> None:
    assert digest_violations(_readings("readings_one_digest_good.json")) == []


@pytest.mark.parametrize(
    ("sample", "needle"),
    [
        ("readings_split_digest_bad.json", "different image digests"),
        ("readings_missing_tier_bad.json", "cloud-dev"),
        ("readings_tag_bad.json", "not a sha256 digest"),
    ],
)
def test_split_missing_or_tagged_runtimes_are_refused(sample: str, needle: str) -> None:
    found = digest_violations(_readings(sample))
    assert found
    assert any(needle in line for line in found)


def test_cli_exits_1_on_split_digests_and_0_on_one(tmp_path: Path) -> None:
    bad = SAMPLES / "readings_split_digest_bad.json"
    good = SAMPLES / "readings_one_digest_good.json"
    assert main([str(REPO), "--readings", str(good)]) == 0
    assert main([str(REPO), "--readings", str(bad)]) == 1


def test_a_fixed_day_soak_in_a_plan_is_refused(tmp_path: Path) -> None:
    root = _tree(tmp_path, "plan_fixed_soak_bad.md", "docs/plans/one_build.md")
    found = soak_violations(root)
    assert any("docs/plans/one_build.md" in line for line in found)


def test_a_fixed_day_soak_in_a_contract_is_refused(tmp_path: Path) -> None:
    root = _tree(tmp_path, "contract_soak_bad.yaml", "contracts/OMN-00000.yaml")
    assert any("contracts/OMN-00000.yaml" in v for v in soak_violations(root))


def test_a_measured_cutover_plan_is_admitted(tmp_path: Path) -> None:
    root = _tree(tmp_path, "plan_measured_cutover_good.md", "docs/plans/one_build.md")
    assert soak_violations(root) == []


def test_real_tree_carries_no_fixed_soak_rule() -> None:
    assert soak_violations(REPO) == []
