# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27474 AC38: migration 104 is vendored as declared.

Failure modes this delivery check catches:
- the migration is absent from the infrastructure forward tree;
- the vendored SQL file differs by even one byte from its approved source,
  omnimarket commit 768da8a08045c40789c1dab6901c95577eb996dd;
- its exact tenant ledger row is missing, duplicated, or has a wrong field;
- its forward-only migration classification is missing or changed.

This test checks delivery metadata and bytes only; the view's counts are covered by
the source repository's PostgreSQL tests.
"""

import hashlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
FORWARD = ROOT / "docker/migrations/forward"
RELATIVE = "nodes/node_projection_savings/104_delegation_savings_free_model_zero.sql"
NODE = "node:node_projection_savings"
# SHA-256 digest of the approved omnimarket source migration.
DIGEST = "492fe1cfe967173a2599d698c9014db1c3ceb924b5b9c1f6d6fb4dc8c0237b36"


def test_migration_104_is_byte_identical_ledgered_and_forward_only() -> None:
    migration = FORWARD / RELATIVE
    assert migration.is_file(), f"missing vendored migration: {RELATIVE}"
    assert hashlib.sha256(migration.read_bytes()).hexdigest() == DIGEST

    ledger = FORWARD / "_ledger/application-migrations.tsv"
    rows = [
        line.split("\t")
        for line in ledger.read_text().splitlines()
        if line.split("\t")[0] == RELATIVE
    ]
    assert rows == [
        [RELATIVE, NODE, NODE, "tenant", f"{NODE}:{Path(RELATIVE).name}", DIGEST]
    ]

    classes = yaml.safe_load((ROOT / "config/migration_classes.yaml").read_text())
    flat: dict[str, str] = {}

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, str):
                    flat[str(key)] = value
                walk(value)

    walk(classes)
    assert flat.get(f"forward/{RELATIVE}") == "forward-only"
