# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28359: the criterion binding check runs at commit, not only in CI.

omnibase_infra#7024 was green on its own checks and red in the merge queue: its
run selected a test subset without
``test_every_repo_contract_binds_every_criterion``, the queue runs the full
suite, and no commit hook ran that test on a contracts change.

Falsifier: drop the hook, take ``contracts/`` out of its ``files`` pattern, or
point its entry at another test, and the named test fails.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
PRECOMMIT = REPO_ROOT / ".pre-commit-config.yaml"
HOOK_ID = "contracts-binds-every-criterion"
TEST_PATH = "tests/ci/test_repo_evidence_caller_workflow_omn20073.py"
TEST_NAME = "test_every_repo_contract_binds_every_criterion"


def _hook() -> dict[str, Any]:
    config = yaml.safe_load(PRECOMMIT.read_text(encoding="utf-8"))
    hooks = [
        hook
        for repo in config["repos"]
        for hook in repo.get("hooks", [])
        if hook.get("id") == HOOK_ID
    ]
    assert len(hooks) == 1, f"exactly one {HOOK_ID} hook is declared"
    return hooks[0]


def test_hook_runs_the_binding_test_at_commit() -> None:
    hook = _hook()
    assert hook["stages"] == ["pre-commit"]
    assert hook["pass_filenames"] is False
    assert f"{TEST_PATH}::{TEST_NAME}" in hook["entry"].split()
    source = (REPO_ROOT / TEST_PATH).read_text(encoding="utf-8")
    assert f"def {TEST_NAME}(" in source


@pytest.mark.parametrize(
    "path",
    ["contracts/OMN-28359.yaml", TEST_PATH, ".pre-commit-config.yaml"],
)
def test_hook_fires_on_a_contract_change(path: str) -> None:
    assert re.search(_hook()["files"], path), f"{HOOK_ID} does not fire on {path}"


@pytest.mark.parametrize(
    "path",
    ["src/omnibase_infra/nodes/foo/contract.yaml", "contracts/sub/OMN-1.yaml"],
)
def test_hook_does_not_fire_off_the_ticket_contracts(path: str) -> None:
    assert not re.search(_hook()["files"], path)
