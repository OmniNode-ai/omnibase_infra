# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-23776 vendor identity for the ticket hand-edit alarm node migrations.

The files are byte-identical copies of omnimarket's node migrations, read at
``70f52620ca02506f2b9c957e8ede58cb86120525`` (omnimarket#6220) from
``src/omnimarket/nodes/node_ticket_hand_edit_alarm_effect/migrations/``. A
vendored file that drifts from that source, or a ledger or class row that no
longer describes it, fails here instead of on omnimarket's sibling gate.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
_FORWARD = _ROOT / "docker" / "migrations" / "forward"
_MANIFEST = _FORWARD / "_ledger" / "application-migrations.tsv"
_CLASSES = _ROOT / "config" / "migration_classes.yaml"

_NODE = "node_ticket_hand_edit_alarm_effect"
_FILES = {
    "0001_create_ticket_hand_edit_tables.sql": "411a575e99905dd16100ac9c7c0d9dbadb20d8bd67f22b8dfbebcc71bf6048cd",
    "0002_grant_omninode_runtime_ticket_hand_edit_tables.sql": "4fad771a3df6b850950e549ce0679b21654e402aee9ca5990d2a390aef11f1e3",
}
_SCOPE = "omninode_internal"
_CLASS = "expand-only"


@pytest.mark.parametrize(("name", "sha256"), sorted(_FILES.items()))
def test_vendored_bytes_match_the_omnimarket_source(name: str, sha256: str) -> None:
    path = _FORWARD / "nodes" / _NODE / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256


@pytest.mark.parametrize(("name", "sha256"), sorted(_FILES.items()))
def test_each_file_has_exactly_one_exact_ledger_row(name: str, sha256: str) -> None:
    artifact_path = f"nodes/{_NODE}/{name}"
    rows = [
        row.split("\t")
        for row in _MANIFEST.read_text(encoding="utf-8").splitlines()
        if row.strip()
    ]
    assert [row for row in rows if row[0] == artifact_path] == [
        [
            artifact_path,
            f"node:{_NODE}",
            f"node:{_NODE}",
            _SCOPE,
            f"node:{_NODE}:{name}",
            sha256,
        ]
    ]


@pytest.mark.parametrize("name", sorted(_FILES))
def test_each_file_has_its_migration_class(name: str) -> None:
    classes = yaml.safe_load(_CLASSES.read_text(encoding="utf-8"))["migrations"]
    assert classes[f"forward/nodes/{_NODE}/{name}"] == _CLASS


def test_the_grant_withholds_delete() -> None:
    sql = (
        _FORWARD
        / "nodes"
        / _NODE
        / "0002_grant_omninode_runtime_ticket_hand_edit_tables.sql"
    ).read_text(encoding="utf-8")
    assert "GRANT SELECT, INSERT, UPDATE" in sql
    assert "DELETE" not in sql.replace("NOT DELETE", "")
