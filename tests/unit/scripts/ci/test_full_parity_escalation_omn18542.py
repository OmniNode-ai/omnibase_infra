# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-18542 AC1: a selection that needs full-suite shard parity runs the full suite.

A narrowed run is capped one shard below the full-suite count, because the
pre-push verifier reads that denominator as proof of a full-suite run. A
selection wide enough to need the full count was therefore packed onto fewer,
denser shards than the full-suite path gives the same work. It now escalates.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from scripts.ci import detect_test_paths as selector
from scripts.ci.test_selection_models import ModelTestSelection

pytestmark = pytest.mark.unit

ADJ = Path(__file__).resolve().parents[4] / "scripts/ci/test_selection_adjacency.yaml"

# The selection `detect-changes` emitted for omnibase_infra#3652.
TEN_PATHS = [
    "scripts/ci/tests/",
    "scripts/tests/",
    "tests/ci/",
    "tests/integration/",
    "tests/scripts/",
    "tests/test_no_redaction_placeholder_in_docker.py",
    "tests/unit/",
    "tests/unit/docker/",
    "tests/unit/infra/",
    "tests/unit/scripts/",
]


def _select(monkeypatch: pytest.MonkeyPatch, paths: list[str]) -> ModelTestSelection:
    monkeypatch.setattr(selector, "_resolve", lambda changed, config: list(paths))
    return selector.compute_selection(
        changed_files=["config/some_new_service.yaml"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )


def test_ten_path_selection_is_given_the_full_suite_shard_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selection = _select(monkeypatch, TEN_PATHS)
    population = selector.collectable_test_file_count(TEN_PATHS)
    expected = selector._FULL_SUITE_SPLIT_COUNT

    assert selection.split_count >= expected, (
        f"selection {TEN_PATHS} holds {population} of "
        f"{selector.full_suite_test_file_count()} collectable modules and needs "
        f"{expected} shards; the selector returned {selection.split_count}"
    )
    per_shard = math.ceil(population / selection.split_count)
    target = math.ceil(selector.full_suite_test_file_count() / expected)
    assert per_shard <= target, (
        f"selection {TEN_PATHS} puts {per_shard} modules on a shard against the "
        f"full-suite target of {target}"
    )
    # The full-suite shard count is minted only by a real full-suite run.
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == "selection_needs_full_parity"
    assert selection.selected_paths == ["tests/"]


def test_a_leaf_selection_is_not_escalated(monkeypatch: pytest.MonkeyPatch) -> None:
    selection = _select(monkeypatch, ["tests/unit/cli/"])

    assert selection.split_count == 1
    assert selection.is_full_suite is False
