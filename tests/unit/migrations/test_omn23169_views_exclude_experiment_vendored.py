# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-23169: the view migrations that leave experiment rows out are vendored.

Failure modes this delivery check catches:
- a migration is absent from the infrastructure forward tree;
- a vendored SQL file differs by even one byte from its source,
  omnimarket#8856 at 25436513c70e1e5b2d41d25bb792037fedf01f9b;
- its tenant ledger row is missing, duplicated, or has a wrong field;
- its forward-only migration classification is missing or changed.

This test checks delivery metadata and bytes only; the view totals are covered by
the source repository's tests.
"""

import hashlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
FORWARD = ROOT / "docker/migrations/forward"


@pytest.mark.parametrize(
    ("node_name", "file_name", "digest"),
    [
        (
            "node_projection_delegation",
            "0075_delegation_views_exclude_experiment.sql",
            "c966c0bf9242ebd45281fa9013c436be40f295db6aae3f0eda395f41d42c49cf",
        ),
        (
            "node_projection_savings",
            "105_savings_views_exclude_experiment.sql",
            "6649a227a4e08db4beb7455b423c19f9f88812168243d18cdcf2de4a96156c82",
        ),
        (
            "node_projection_savings",
            "106_savings_overview_excludes_experiment.sql",
            "e41c66689b69e2b352771eb376258a7cc34663a0b33a068041127e6d6f5e29b9",
        ),
    ],
)
def test_view_migration_is_byte_identical_ledgered_and_forward_only(
    node_name: str, file_name: str, digest: str
) -> None:
    relative = f"nodes/{node_name}/{file_name}"
    node = f"node:{node_name}"
    migration = FORWARD / relative
    assert migration.is_file(), f"missing vendored migration: {relative}"
    assert hashlib.sha256(migration.read_bytes()).hexdigest() == digest

    ledger = FORWARD / "_ledger/application-migrations.tsv"
    rows = [
        line.split("\t")
        for line in ledger.read_text().splitlines()
        if line.split("\t")[0] == relative
    ]
    assert rows == [[relative, node, node, "tenant", f"{node}:{file_name}", digest]]

    classes = yaml.safe_load((ROOT / "config/migration_classes.yaml").read_text())
    flat: dict[str, str] = {}

    def walk(entry: object) -> None:
        if isinstance(entry, dict):
            for key, value in entry.items():
                if isinstance(value, str):
                    flat[str(key)] = value
                walk(value)

    walk(classes)
    assert flat.get(f"forward/{relative}") == "forward-only"


def test_the_savings_view_keeps_the_free_model_rule_of_the_view_it_replaces() -> None:
    # The experiment view applies after 104_delegation_savings_free_model_zero and
    # replaces the same view, so a definition taken from 103 would drop its rule.
    savings = FORWARD / "nodes/node_projection_savings"
    earlier = (savings / "104_delegation_savings_free_model_zero.sql").read_text()
    later = (savings / "105_savings_views_exclude_experiment.sql").read_text()
    rule = "LIKE '%:free'"
    assert earlier.count(rule) == 2
    assert later.count(rule) == 2
