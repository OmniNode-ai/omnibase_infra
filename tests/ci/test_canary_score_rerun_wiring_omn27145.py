# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The capability_scores 0002-after-0003 proof must execute in the Migration Integration job.

The sharded test splits deselect ``ephemeral_pg`` and the Migration Integration
Test job selects those proofs by path with ``ONEX_MIGRATION_PROOF_REQUIRE_PG=1``,
so a missing backend fails there instead of skipping. A proof that carries only
the ``integration`` marker runs in a split, where a runner without psql or docker
skips it and the green is vacuous. These checks hold the placement: every case
marked ``ephemeral_pg`` and the module named by path in the job's step.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
PROOF = (
    "tests/integration/migrations/test_canary_score_0002_rerun_after_0003_omn27064.py"
)
CI_WORKFLOW = REPO_ROOT / ".github/workflows/ci.yml"


def test_every_proof_case_is_deselected_from_the_splits_by_marker() -> None:
    tree = ast.parse((REPO_ROOT / PROOF).read_text(encoding="utf-8"))
    cases = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    ]
    assert len(cases) == 3
    unmarked = [
        node.name
        for node in cases
        if "pytest.mark.ephemeral_pg"
        not in {ast.unparse(d) for d in node.decorator_list}
    ]
    assert unmarked == []


def test_the_migration_integration_job_executes_the_proof_module_by_path() -> None:
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")
    step = re.search(
        r"EphemeralPostgres live-apply proofs \(OMN-19550\).*?-m ephemeral_pg",
        workflow,
        re.S,
    )
    assert step is not None
    assert "ONEX_MIGRATION_PROOF_REQUIRE_PG" in step.group(0)
    assert PROOF in step.group(0)
