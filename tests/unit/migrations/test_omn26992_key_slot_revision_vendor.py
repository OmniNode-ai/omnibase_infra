# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26992 AC16 deployment identity for the key slot and revision migration.

Catch a missing or edited vendor of omnimarket's node_projection_tenant_credentials
migration 0011, an absent, duplicated or wrong tenant-ledger binding, a ledger
checksum that is not the vendored file's own, and a class other than expand-only
for a migration that only adds nullable columns.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
NODE = "node_projection_tenant_credentials"
FILENAME = "0011_tenant_credentials_key_slot_revision.sql"
ARTIFACT = f"nodes/{NODE}/{FILENAME}"
SHA256 = "ffcf23f16933328999efa470b25decd3b12d53d34ba810d1f41d65788a7a5b2f"
BLOB = "e9dbb71476f472908b2fbd01fd8bcdabeb1fdf39"
FORWARD = ROOT / "docker/migrations/forward"


def _ledger_rows() -> list[list[str]]:
    lines = (
        (FORWARD / "_ledger/application-migrations.tsv")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    return [line.split("\t") for line in lines if line.split("\t", 1)[0] == ARTIFACT]


def test_vendor_is_the_exact_key_slot_revision_source() -> None:
    path = FORWARD / ARTIFACT
    assert path.is_file(), "key slot revision migration was not vendored"
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == SHA256
    assert (
        hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()
        == BLOB
    )


def test_tenant_ledger_binds_the_exact_vendor_once() -> None:
    assert _ledger_rows() == [
        [
            ARTIFACT,
            f"node:{NODE}",
            f"node:{NODE}",
            "tenant",
            f"node:{NODE}:{FILENAME}",
            SHA256,
        ]
    ]


def test_ledger_sha_is_the_vendored_file_hash() -> None:
    data = (FORWARD / ARTIFACT).read_bytes()
    assert [row[5] for row in _ledger_rows()] == [hashlib.sha256(data).hexdigest()]


def test_nullable_column_adds_are_classified_expand_only() -> None:
    classes = yaml.safe_load(
        (ROOT / "config/migration_classes.yaml").read_text(encoding="utf-8")
    )
    assert classes["migrations"].get(f"forward/{ARTIFACT}") == "expand-only"
