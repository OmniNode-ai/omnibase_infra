# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Pin the work-ledger pr-subject migration to the omnimarket bytes (OMN-20413).

omnimarket's node_projection_work_ledger 0014_work_ledger_latest_pr_subject.sql
(omnimarket 5dfb906e69, OMN-27462) is vendored byte-for-byte. These checks cover
the digest, the checksum-bound ledger row, the migration class and the absence
of a fence. The sibling 0014 grant file keeps its own distinct name.
"""

import hashlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
_FORWARD = _ROOT / "docker/migrations/forward"
_NODE = "node_projection_work_ledger"
_NAME = "0014_work_ledger_latest_pr_subject.sql"
_SHA256 = "844d2ed26ce9f8a61f7fee189420bca69d81dfba1ee689b888b00fdce9628e62"


def test_vendored_bytes_match_the_pinned_omnimarket_source() -> None:
    path = _FORWARD / "nodes" / _NODE / _NAME
    assert hashlib.sha256(path.read_bytes()).hexdigest() == _SHA256


def test_the_vendor_has_exactly_one_checksum_bound_ledger_row() -> None:
    artifact = f"nodes/{_NODE}/{_NAME}"
    rows = [
        line.split("\t")
        for line in (_FORWARD / "_ledger/application-migrations.tsv")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    assert [row for row in rows if row[0] == artifact] == [
        [
            artifact,
            f"node:{_NODE}",
            f"node:{_NODE}",
            "omninode_internal",
            f"node:{_NODE}:{_NAME}",
            _SHA256,
        ]
    ]


def test_the_vendor_is_declared_with_its_class() -> None:
    classes = yaml.safe_load((_ROOT / "config/migration_classes.yaml").read_text())
    assert classes["migrations"][f"forward/nodes/{_NODE}/{_NAME}"] == "forward-only"


def test_the_migration_is_not_fenced() -> None:
    fenced = yaml.safe_load((_FORWARD / "fenced-node-migrations.yaml").read_text())
    ids = {entry["id"] for entry in fenced["fenced_node_migrations"]}
    assert f"node:{_NODE}:{_NAME}" not in ids
