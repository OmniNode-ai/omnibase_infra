# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The usage writer's grants reach a fenced database (OMN-26056).

omnimarket's node_projection_usage_by_model_day 0006 grants tenant_projection_writer SELECT, INSERT and UPDATE on the
usage tables. 0001 holds the same grants with FORCE row-level security and stays fenced.

Failure modes this file catches:
  F1 the vendored file is absent, so no lane ever applies the grants;
  F2 its bytes differ from the omnimarket source (pinned here by git blob id);
  F3 its ledger row is absent, carries another sha256, or the wrong scope;
  F4 the fence list names it, so a fenced database still refuses the writer.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_FORWARD = _ROOT / "docker" / "migrations" / "forward"
_NODE = "node:node_projection_usage_by_model_day"
_FILE = "0006_grant_tenant_projection_writer_usage_by_model_day.sql"
_REL = f"nodes/node_projection_usage_by_model_day/{_FILE}"
_VENDORED = _FORWARD / _REL
# git blob id of omnimarket's copy of the same file.
_SOURCE_BLOB = "e55e77959e83ba024bdc80c99901fe1b208aecae"


def _blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def test_the_vendored_migration_is_the_omnimarket_source_byte_for_byte() -> None:
    assert _VENDORED.is_file(), f"{_REL} is not vendored"
    assert _blob_id(_VENDORED.read_bytes()) == _SOURCE_BLOB


def test_the_ledger_row_binds_the_vendored_bytes_in_the_tenant_scope() -> None:
    ledger = _FORWARD / "_ledger" / "application-migrations.tsv"
    rows = [
        line.split("\t")
        for line in ledger.read_text(encoding="utf-8").splitlines()
        if line.startswith(_REL + "\t")
    ]
    assert len(rows) == 1, f"expected one ledger row for {_REL}, found {len(rows)}"
    assert rows[0][3] == "tenant"
    assert rows[0][4] == f"{_NODE}:{_FILE}"
    assert rows[0][5] == hashlib.sha256(_VENDORED.read_bytes()).hexdigest()


def test_the_grants_are_not_fenced() -> None:
    fence = yaml.safe_load(
        (_FORWARD / "fenced-node-migrations.yaml").read_text(encoding="utf-8")
    )
    fenced = {entry["id"] for entry in fence["fenced_node_migrations"]}
    assert f"{_NODE}:0001_grant_usage_by_model_day.sql" in fenced
    assert f"{_NODE}:{_FILE}" not in fenced
