# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The column of an rsd try's model call ids comes from omnimarket's file (OMN-28551).

omnimarket's eval-results projection writes the column, so it must exist before that writer
starts. The file lands here first and omnimarket's change follows the release that carries it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_FORWARD = _ROOT / "docker" / "migrations" / "forward"
_REL = "nodes/node_projection_eval_results/0003_add_model_call_ids.sql"
# The git blob id of omnimarket's source file.
_BLOB = "f1b56572e6d15d885f72e9c55c1f27a699bc9594"
_OWNER = "node:node_projection_eval_results"


def test_model_call_ids_file_is_the_omnimarket_source() -> None:
    data = (_FORWARD / _REL).read_bytes()
    assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == _BLOB


def test_model_call_ids_ledger_row_binds_the_vendored_bytes() -> None:
    ledger = _FORWARD / "_ledger" / "application-migrations.tsv"
    rows = [
        line.split("\t")
        for line in ledger.read_text(encoding="utf-8").splitlines()
        if line.startswith(_REL + "\t")
    ]
    assert len(rows) == 1
    name = _REL.rsplit("/", 1)[1]
    assert rows[0][1:5] == [_OWNER, _OWNER, "tenant", f"{_OWNER}:{name}"]
    assert rows[0][5] == hashlib.sha256((_FORWARD / _REL).read_bytes()).hexdigest()


def test_model_call_ids_file_is_declared_expand_only() -> None:
    classes = _ROOT / "config" / "migration_classes.yaml"
    declared = yaml.safe_load(classes.read_text(encoding="utf-8"))["migrations"]
    assert declared.get("forward/" + _REL) == "expand-only"
