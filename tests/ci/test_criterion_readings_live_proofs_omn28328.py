# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The live proofs of the control columns are run by a CI job (OMN-28328).

The sharded splits deselect ``ephemeral_pg``, so a marked file that no step
names never runs in CI. The artifact is the recorded output of the step's own
command on this file (provenance in the file).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
PROOFS = "tests/unit/migrations/test_criterion_readings_omn28328.py"


def _live_proofs() -> set[str]:
    tree = ast.parse((REPO / PROOFS).read_text(encoding="utf-8"))
    return {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(
            ast.unparse(d) == "pytest.mark.ephemeral_pg" for d in node.decorator_list
        )
    }


@pytest.mark.unit
@pytest.mark.live_contact("tests/fixtures/omn28328/control_columns_live_run.json")
def test_the_recorded_run_passed_every_live_proof_the_ci_step_names(
    recorded_response: dict[str, Any],
) -> None:
    workflow = (REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    step = re.search(
        r"EphemeralPostgres live-apply proofs \(OMN-19550\).*?-m ephemeral_pg",
        workflow,
        flags=re.DOTALL,
    )
    assert step is not None
    assert PROOFS in step.group(0)
    assert recorded_response["exit_code"] == 0
    assert _live_proofs()
    assert set(recorded_response["passed"]) == _live_proofs()
