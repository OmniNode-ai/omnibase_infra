# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Deployment identity of the usage node migration 0005 (OMN-21161), not page acceptance.

The digest was measured from the omnimarket source the vendor is copied from,
node_projection_usage_by_model_day/migrations/0005 at omnimarket commit
1f47f14710 (omnimarket#8296), which makes the four-column unique index the primary
key of usage_by_model_day. Failure modes: the vendored file drifts from its source,
loses its checksum-bound ledger row, or is declared with a class other than contract.
"""

import hashlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
_FORWARD = _ROOT / "docker/migrations/forward"
_NODE = "node_projection_usage_by_model_day"
_NAME = "0005_usage_by_model_day_tier_key.sql"
_SHA256 = "fb4773a2afc96ad25f5fb5b42d527130877d75243cf1ffc016529ba7a0510a19"


def test_vendored_bytes_match_the_pinned_omnimarket_source() -> None:
    artifact = _FORWARD / "nodes" / _NODE / _NAME
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == _SHA256


def test_the_vendor_promotes_the_tier_key_index_to_the_primary_key() -> None:
    sql = (_FORWARD / "nodes" / _NODE / _NAME).read_text()
    assert "PRIMARY KEY USING INDEX usage_by_model_day_tier_key" in sql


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
            "tenant",
            f"node:{_NODE}:{_NAME}",
            _SHA256,
        ]
    ]


def test_the_vendor_is_declared_contract() -> None:
    classes = yaml.safe_load((_ROOT / "config/migration_classes.yaml").read_text())
    key = f"forward/nodes/{_NODE}/{_NAME}"
    assert classes["migrations"][key] == "contract"
