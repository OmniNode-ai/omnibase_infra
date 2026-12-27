# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The fingerprint table gets its applied places from omnimarket's file (OMN-28338).

omnimarket's runtime-error fingerprint writer keeps, on the fingerprint row, the
topic places it has applied, so that a record read again adds nothing. The column
must exist before that writer starts, so the file lands here first and
omnimarket's change follows the release that carries it.

Failure modes this file catches:
  F1 the vendored file is absent, so no lane adds the column before the writer needs it;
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
        "nodes/node_projection_runtime_error_fingerprints/0003_add_applied_places.sql",
        "cbc444148c379ced681efe3e0f90dd6982f6ff01",
        "omninode_internal",
    ),
]


def _blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


@pytest.mark.parametrize(("rel", "blob", "scope"), _FILES)
def test_applied_places_file_is_the_omnimarket_source(
    rel: str, blob: str, scope: str
) -> None:
    vendored = _FORWARD / rel
    assert vendored.is_file(), f"{rel} is not vendored"
    assert _blob_id(vendored.read_bytes()) == blob


@pytest.mark.parametrize(("rel", "blob", "scope"), _FILES)
def test_applied_places_ledger_row_binds_the_vendored_bytes(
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
def test_applied_places_file_is_declared_forward_only(
    rel: str, blob: str, scope: str
) -> None:
    declared = yaml.safe_load(_CLASSES.read_text(encoding="utf-8"))["migrations"]
    assert declared.get("forward/" + rel) == "forward-only"
