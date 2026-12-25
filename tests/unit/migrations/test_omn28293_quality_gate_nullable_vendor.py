# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28293 vendor identity of node_projection_delegation 0074.

Catch a missing or edited vendor of the migration that lets
delegation_events.quality_gate_passed be NULL, an absent or wrong tenant-ledger
binding, and a class other than forward-only.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
NODE = "node_projection_delegation"
FILENAME = "0074_delegation_events_quality_gate_passed_nullable.sql"
FORWARD = ROOT / "docker/migrations/forward"
ARTIFACT = f"nodes/{NODE}/{FILENAME}"
SHA256 = "cd0d324429e76a44a8e08590c6df564ecbd0205b0cac5f91f67e2b74ca2b66e5"
BLOB = "02dc023369b1de7e7ddb7becc0b1e77aa57680d2"


def test_vendor_is_the_exact_omnimarket_source() -> None:
    path = FORWARD / ARTIFACT
    assert path.is_file(), f"{FILENAME} was not vendored"
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == SHA256
    header = b"blob %d\0" % len(data)
    assert hashlib.sha1(header + data, usedforsecurity=False).hexdigest() == BLOB


def test_tenant_ledger_binds_the_exact_vendor_once() -> None:
    lines = (
        (FORWARD / "_ledger/application-migrations.tsv")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    rows = [line.split("\t") for line in lines if line.split("\t", 1)[0] == ARTIFACT]
    assert rows == [
        [
            ARTIFACT,
            f"node:{NODE}",
            f"node:{NODE}",
            "tenant",
            f"node:{NODE}:{FILENAME}",
            SHA256,
        ]
    ]


def test_migration_is_classified_forward_only() -> None:
    classes = yaml.safe_load(
        (ROOT / "config/migration_classes.yaml").read_text(encoding="utf-8")
    )
    assert classes["migrations"].get(f"forward/{ARTIFACT}") == "forward-only"
