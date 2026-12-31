# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27064: savings view steps 0076, 105, 106 and 107 are vendored as declared.

Failure modes this delivery check catches:
- one of the four migrations is absent from the infrastructure forward tree;
- a vendored SQL file differs by even one byte from its approved source,
  omnimarket commit 7f0610a81aab36e4a08081447d4e983e5cbc4c02;
- its exact tenant ledger row is missing, duplicated, or has a wrong field;
- its forward-only migration classification is missing or changed;
- step 107's savings_priced_byok_pairs table is missing from the local
  topology instance, or is not pruned from derived table grants even though
  step 107 grants DELETE on it to tenant_projection_writer.

This test checks delivery metadata and bytes only; the view results are covered by
the source repository's PostgreSQL tests.
"""

import hashlib
from pathlib import Path

import pytest
import yaml

from omnibase_infra.handlers.handler_table_grant_derivation.handler import (
    PRUNED_RELATIONS,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
FORWARD = ROOT / "docker/migrations/forward"
# SHA-256 digests of the approved omnimarket source migrations.
ROWS: list[tuple[str, str, str]] = [
    (
        "node_projection_delegation",
        "0076_delegation_views_exclude_experiment.sql",
        "c966c0bf9242ebd45281fa9013c436be40f295db6aae3f0eda395f41d42c49cf",
    ),
    (
        "node_projection_savings",
        "105_savings_views_read_one_tenant.sql",
        "cf7847e678dfd8d9c4fdd7038b2bbad041a0a1c3c570e68f60d1d9f667febfb5",
    ),
    (
        "node_projection_savings",
        "106_savings_views_exclude_experiment.sql",
        "5afba6c4c2d371352315ddaeb19dcf4f621654b7f79ab9df283b37ab6ca00ad3",
    ),
    (
        "node_projection_savings",
        "107_delegation_savings_byok_price.sql",
        "169612df722fd87e8ceed5a6cb0de09bdb4416e7f3e8824d42f3b2074f6fca0b",
    ),
]


@pytest.mark.parametrize(("node_name", "file_name", "digest"), ROWS)
def test_savings_view_step_is_byte_identical_ledgered_and_forward_only(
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
    assert rows == [
        [relative, node, node, "tenant", f"{node}:{Path(relative).name}", digest]
    ]

    classes = yaml.safe_load((ROOT / "config/migration_classes.yaml").read_text())
    flat: dict[str, str] = {}

    def walk(node_obj: object) -> None:
        if isinstance(node_obj, dict):
            for key, value in node_obj.items():
                if isinstance(value, str):
                    flat[str(key)] = value
                walk(value)

    walk(classes)
    assert flat.get(f"forward/{relative}") == "forward-only"


def test_step_107_byok_pairs_is_topologized_and_pruned() -> None:
    migration = (
        FORWARD / "nodes/node_projection_savings/107_delegation_savings_byok_price.sql"
    )
    assert migration.is_file()
    assert (
        "GRANT DELETE ON public.savings_priced_byok_pairs TO tenant_projection_writer;"
        in migration.read_text().splitlines()
    )

    local = (ROOT / "src/omnibase_infra/topology/instances/local.yaml").read_text()
    assert "savings_priced_byok_pairs" in local
    assert ("public", "savings_priced_byok_pairs") in PRUNED_RELATIONS
