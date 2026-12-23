# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26106: every ``pytest -k`` check in the ticket contract selects a test.

omnibase_infra#6445 removed the stability follow and its test, and three checks in
``contracts/OMN-26106.yaml`` kept selecting it with ``-k``. pytest selects nothing and
exits 5, so AC2 and AC3 could not be verified. The contract is read as committed at
``HEAD``, as the sibling retirement test reads it: the hosted control copies the new
contract over the older commit's tree, so a working-tree read could not tell the two
apart.
"""

from __future__ import annotations

import ast
import os
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_CONTRACT = "contracts/OMN-26106.yaml"


def _keyword_checks() -> list[tuple[str, str, list[str]]]:
    """Return (item id, keyword, test files) for each committed ``pytest -k`` check."""
    text = subprocess.run(
        ["git", "show", f"HEAD:{_CONTRACT}"],
        cwd=_ROOT,
        env=scrub_git_location_env(os.environ),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    found: list[tuple[str, str, list[str]]] = []
    for item in yaml.safe_load(text)["dod_evidence"]:
        for check in item["checks"]:
            tokens = shlex.split(str(check["check_value"]))
            if check["check_type"] == "test_passes" and "-k" in tokens:
                files = [token for token in tokens if token.endswith(".py")]
                found.append((item["id"], tokens[tokens.index("-k") + 1], files))
    return found


def test_every_keyword_check_in_the_contract_selects_a_test() -> None:
    checks = _keyword_checks()
    assert checks, "the contract has no -k check, so this test would prove nothing"
    empty: list[str] = []
    for item_id, keyword, files in checks:
        # A keyword expression would need pytest's own matcher, not a substring read.
        assert keyword.isidentifier(), (item_id, keyword)
        names = [
            node.name
            for path in files
            for node in ast.walk(ast.parse((_ROOT / path).read_text(encoding="utf-8")))
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            and node.name.startswith("test_")
        ]
        if not any(keyword in name for name in names):
            empty.append(f"{item_id}: -k {keyword} selects no test in {files}")
    assert not empty, empty
