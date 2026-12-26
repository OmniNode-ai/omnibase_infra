# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The two totals tables get their list of applied records from omnimarket's files (OMN-28335).

omnimarket's cost and skill writers add a record onto a minute row. A record that is
delivered twice was added twice. The new writers append the record's identity to the
row and skip a row that already holds it, so the column must exist before they start.
These files therefore land here first, and omnimarket's change follows the release
that carries them.

Failure modes this file catches:
  F1 a vendored file is absent, so no lane adds the column before the writer needs it;
  F2 its bytes differ from the omnimarket source (pinned here by git blob id);
  F3 its ledger row is absent, carries another sha256, or the wrong scope;
  F4 its class is absent or is not forward-only.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_FORWARD = _ROOT / "docker" / "migrations" / "forward"
_LEDGER = _FORWARD / "_ledger" / "application-migrations.tsv"
_CLASSES = _ROOT / "config" / "migration_classes.yaml"
# (vendored path, git blob id of omnimarket's source file, scope of the ledger row)
_FILES = [
    (
        "nodes/node_projection_cost_by_repo/0002_cost_by_repo_applied_records.sql",
        "6a64416f7f5efbe579e4822d422c8e1394783a46",
        "omninode_internal",
    ),
    (
        "nodes/node_projection_skill_executions/0003_skill_execution_applied_records.sql",
        "6afb09d34e65b59a3b67048ba7dc64158afd5906",
        "tenant",
    ),
]


def _blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


@pytest.mark.parametrize(("rel", "blob", "scope"), _FILES)
def test_applied_records_file_is_the_omnimarket_source(
    rel: str, blob: str, scope: str
) -> None:
    vendored = _FORWARD / rel
    assert vendored.is_file(), f"{rel} is not vendored"
    assert _blob_id(vendored.read_bytes()) == blob


@pytest.mark.parametrize(("rel", "blob", "scope"), _FILES)
def test_applied_records_ledger_row_binds_the_vendored_bytes(
    rel: str, blob: str, scope: str
) -> None:
    rows = [
        line.split("\t")
        for line in _LEDGER.read_text(encoding="utf-8").splitlines()
        if line.startswith(rel + "\t")
    ]
    assert len(rows) == 1, f"expected one ledger row for {rel}, found {len(rows)}"
    _, node, name = rel.split("/")
    owner = f"node:{node}"
    assert rows[0][1:5] == [owner, owner, scope, f"{owner}:{name}"]
    assert rows[0][5] == hashlib.sha256((_FORWARD / rel).read_bytes()).hexdigest()


@pytest.mark.parametrize(("rel", "blob", "scope"), _FILES)
def test_applied_records_file_is_declared_forward_only(
    rel: str, blob: str, scope: str
) -> None:
    declared = yaml.safe_load(_CLASSES.read_text(encoding="utf-8"))["migrations"]
    assert declared.get("forward/" + rel) == "forward-only"
