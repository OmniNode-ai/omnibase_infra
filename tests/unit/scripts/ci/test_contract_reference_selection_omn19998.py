# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A changed `contracts/` file selects the tests that name it (OMN-19998).

omnibase_infra#6453 (head 0a4dd13e5) changed `contracts/OMN-19998.yaml`. The
selector treated `contracts/` as no mapped zone, so
`tests/ci/test_contract_retired_labels_omn19998.py`, which reads that contract
off disk, was not selected. A contract is read by tests exactly as a script is,
so it gets the same file-grain reference scan.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.ci.detect_test_paths import (
    resolve_test_paths,
    script_reference_test_paths,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
ADJ = REPO_ROOT / "scripts/ci/test_selection_adjacency.yaml"
NAMING_TEST = "tests/ci/test_contract_retired_labels_omn19998.py"

# The changed-file list of omnibase_infra#6453 at head 0a4dd13e5.
PR_6453_CHANGED_FILES = [
    "contracts/OMN-19998.yaml",
    "scripts/deploy-agent/deploy_agent/executor.py",
    "src/omnibase_infra/handlers/handler_dev_boot_guard.py",
    "tests/integration/handlers/test_dev_boot_guard_ledger_proof_omn25942.py",
    "tests/unit/handlers/test_handler_dev_boot_guard_ledger_proof_workspace_root_omn19998.py",
    "tests/unit/handlers/test_handler_dev_boot_guard_proof_failure_tail_omn26316.py",
    "tests/unit/handlers/test_handler_dev_boot_guard_status_append_env_omn26316.py",
]


def test_pr_6453_replay_selects_the_module_that_reads_the_contract() -> None:
    paths = resolve_test_paths(PR_6453_CHANGED_FILES, adjacency_path=ADJ)

    assert NAMING_TEST in paths, paths


def test_changed_contract_selects_at_file_grain_not_the_whole_ci_tree() -> None:
    scan = script_reference_test_paths(["contracts/OMN-19998.yaml"])

    assert NAMING_TEST in scan.selected_paths
    assert "tests/ci/" not in scan.selected_paths


def test_unnamed_contract_selects_nothing(tmp_path: Path) -> None:
    (tmp_path / "contracts").mkdir()
    (tmp_path / "contracts" / "OMN-1.yaml").write_text("x: 1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text(
        "def test_a(): ...\n", encoding="utf-8"
    )

    scan = script_reference_test_paths(["contracts/OMN-1.yaml"], repo_root=tmp_path)

    assert scan.selected_paths == frozenset()


def test_contract_basename_is_used_only_when_repo_unique(tmp_path: Path) -> None:
    for sub in ("contracts", "other"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "c.yaml").write_text("x: 1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text('p = "c.yaml"\n', encoding="utf-8")

    scan = script_reference_test_paths(["contracts/c.yaml"], repo_root=tmp_path)

    assert scan.selected_paths == frozenset()
