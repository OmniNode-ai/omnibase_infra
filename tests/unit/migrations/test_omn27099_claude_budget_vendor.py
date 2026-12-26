# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27099: the forward-migration runner carries the Claude budget counter.

omnimarket's daily spending limit locks one row of
``omninode_internal.claude_review_budget_authority`` before each call. The runner
reads only this repository's vendored tree, so both files of the node are held
here byte for byte, declared with their digests and class, and the grant file
gives ``omninode_runtime`` no way to remove the row. The key admits one row.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
FORWARD = REPO / "docker" / "migrations" / "forward"
NODE = "node_claude_review_budget_admission_effect"
TABLE = "claude_review_budget_authority"
CREATE_NAME = f"nodes/{NODE}/0000_create_{TABLE}.sql"
GRANT_NAME = f"nodes/{NODE}/0001_grant_omninode_runtime_{TABLE}.sql"
# The sha256 of the two omnimarket source files at omnimarket#9100 head c5ef42205c.
EXPECTED_DIGESTS = {
    CREATE_NAME: "9a73e855338f8026b4e9137f29a75d339a509deb6e4dffb4fb98090901a9a494",
    GRANT_NAME: "5aebd2076e36836441b7dbcda9b1a705a1bb0a4faaddb0b864e1de5033849b11",
}


@pytest.mark.parametrize("name", sorted(EXPECTED_DIGESTS))
def test_claude_budget_file_is_vendored_and_declared(name: str) -> None:
    body = (FORWARD / name).read_bytes()
    assert hashlib.sha256(body).hexdigest() == EXPECTED_DIGESTS[name]
    ledger = (FORWARD / "_ledger" / "application-migrations.tsv").read_text()
    (row,) = [line for line in ledger.splitlines() if line.startswith(name + "\t")]
    assert row.split("\t")[1:] == [
        f"node:{NODE}",
        f"node:{NODE}",
        "omninode_internal",
        f"node:{NODE}:{Path(name).name}",
        EXPECTED_DIGESTS[name],
    ]
    classes = (REPO / "config" / "migration_classes.yaml").read_text()
    assert f"  forward/{name}: expand-only" in classes


def test_claude_budget_grant_cannot_remove_the_counter_row() -> None:
    body = (FORWARD / GRANT_NAME).read_text()
    (privileges,) = re.findall(
        rf"^GRANT\s+([A-Z, ]+?)\s+ON\s+omninode_internal\.{TABLE}\s+TO\s+omninode_runtime;",
        body,
        flags=re.MULTILINE,
    )
    assert {p.strip() for p in privileges.split(",")} == {
        "SELECT",
        "INSERT",
        "UPDATE",
    }
