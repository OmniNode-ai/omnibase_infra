# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The migration runner carries the table of the providers' price lists (OMN-26688 AC20).

The runner reads only this repository's tree and applies a node file only when the manifest
names it with its digest. omnimarket ships the node with the same two files and is refused
when one byte differs, so the digests stand here too.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
FORWARD = REPO / "docker" / "migrations" / "forward"
NODE = "node_provider_price_refresh_effect"
EXPECTED_DIGESTS = {
    "0001_create_provider_price_lists.sql": "b060f531b7d9d32f93104afa7822b7838da94901ac5b869c8e474979e127452c",
    "0002_grant_omninode_runtime_provider_price_lists.sql": "d7f8b97851d3ddc1c9fcef68cf7d97f7b6fbd2740460ce0b340f8c7d93816ab2",
}


def test_the_node_has_exactly_these_files() -> None:
    held = {path.name for path in (FORWARD / "nodes" / NODE).glob("*")}
    assert held == set(EXPECTED_DIGESTS)


@pytest.mark.parametrize("name", sorted(EXPECTED_DIGESTS))
def test_the_file_is_held_declared_and_classed(name: str) -> None:
    path = f"nodes/{NODE}/{name}"
    digest = hashlib.sha256((FORWARD / path).read_bytes()).hexdigest()
    assert digest == EXPECTED_DIGESTS[name]
    ledger = (FORWARD / "_ledger" / "application-migrations.tsv").read_text()
    rows = [row for row in ledger.splitlines() if row.startswith(path + "\t")]
    assert [row.split("\t")[1:] for row in rows] == [
        [
            f"node:{NODE}",
            f"node:{NODE}",
            "omninode_internal",
            f"node:{NODE}:{name}",
            digest,
        ]
    ]
    classes = (REPO / "config" / "migration_classes.yaml").read_text()
    assert f"  forward/{path}: expand-only" in classes
