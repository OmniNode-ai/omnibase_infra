# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""usage_by_model_day keys by route: the vendored contract migration (OMN-21161).

omnimarket's node_projection_usage_by_model_day 0005 makes
(tenant_id, usage_day, model_id, cost_tier_name) the primary key of
public.usage_by_model_day. It drops and re-adds the primary key, so it is the
destructive half of OMN-21015's expand step and a rollback barrier.

Failure modes this file catches:
  F1 the vendored file is absent, so no lane ever applies the contract step;
  F2 its bytes differ from the omnimarket source (pinned here by git blob id);
  F3 its ledger row is absent, carries another sha256, or the wrong scope;
  F4 it is declared forward-only rather than contract -- the class checker
     accepts forward-only for any file, so only this test sees the downgrade.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_REL = "nodes/node_projection_usage_by_model_day/0005_usage_by_model_day_tier_key.sql"
_VENDORED = _ROOT / "docker" / "migrations" / "forward" / _REL
_LEDGER = (
    _ROOT
    / "docker"
    / "migrations"
    / "forward"
    / "_ledger"
    / "application-migrations.tsv"
)
_CLASSES = _ROOT / "config" / "migration_classes.yaml"
# git blob id of omnimarket's src/omnimarket/nodes/node_projection_usage_by_model_day/
# migrations/0005_usage_by_model_day_tier_key.sql at omnimarket#8296.
_SOURCE_BLOB = "f6292be2793dd1ab3c3e39a9abfd58ca03048ee9"


def _blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def test_the_vendored_migration_is_the_omnimarket_source_byte_for_byte() -> None:
    assert _VENDORED.is_file(), f"{_REL} is not vendored"
    assert _blob_id(_VENDORED.read_bytes()) == _SOURCE_BLOB


def test_the_ledger_row_binds_the_vendored_bytes_in_the_tenant_scope() -> None:
    rows = [
        line.split("\t")
        for line in _LEDGER.read_text(encoding="utf-8").splitlines()
        if line.startswith(_REL + "\t")
    ]
    assert len(rows) == 1, f"expected one ledger row for {_REL}, found {len(rows)}"
    row = rows[0]
    assert row[3] == "tenant"
    assert (
        row[4]
        == "node:node_projection_usage_by_model_day:0005_usage_by_model_day_tier_key.sql"
    )
    assert row[5] == hashlib.sha256(_VENDORED.read_bytes()).hexdigest()


def test_the_migration_is_declared_the_contract_half() -> None:
    declared = yaml.safe_load(_CLASSES.read_text(encoding="utf-8"))["migrations"]
    assert declared.get("forward/" + _REL) == "contract"
