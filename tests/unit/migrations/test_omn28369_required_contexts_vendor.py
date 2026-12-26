# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28369: the forward-migration runner carries the required_contexts table.

The required-contexts projection writes
``omninode_internal.required_contexts`` and the runner reads only this
repository's vendored tree, so the node's create migration is held here byte for
byte and declared with its digest and class. The schema's default privileges
reach the runtime role as soon as the table exists, so the same change grants
it explicitly (with the cursor sequence) and lists it in the topology.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
FORWARD = REPO / "docker" / "migrations" / "forward"
NODE = "node_projection_required_contexts"
NAME = f"nodes/{NODE}/0001_required_contexts.sql"
# The sha256 of the omnimarket source file at omnimarket#9192 head 22d7fdc45c.
EXPECTED_DIGEST = "4af1d643a24f8a6022ce04b4050a53747b10f4755cb11c81be6ee2868a4715d0"


def test_required_contexts_migration_is_vendored() -> None:
    body = (FORWARD / NAME).read_bytes()
    assert hashlib.sha256(body).hexdigest() == EXPECTED_DIGEST
    ledger = (FORWARD / "_ledger" / "application-migrations.tsv").read_text()
    (row,) = [line for line in ledger.splitlines() if line.startswith(NAME + "\t")]
    assert row.split("\t")[1:] == [
        f"node:{NODE}",
        f"node:{NODE}",
        "omninode_internal",
        f"node:{NODE}:{Path(NAME).name}",
        EXPECTED_DIGEST,
    ]
    classes = (REPO / "config" / "migration_classes.yaml").read_text()
    assert f"  forward/{NAME}: forward-only" in classes


def test_required_contexts_runtime_grant_has_the_sequence_and_no_delete() -> None:
    body = (
        FORWARD / "nodes" / NODE / "0002_grant_omninode_runtime_required_contexts.sql"
    ).read_text()
    grants = re.findall(r"^GRANT\b[^;]*;", body, flags=re.MULTILINE)
    assert any("required_contexts_projection_cursor_seq" in g for g in grants)
    for grant in grants:
        assert not re.search(r"\b(DELETE|TRUNCATE|ALL)\b", grant)


INSTANCES = sorted((REPO / "src/omnibase_infra/topology/instances").glob("*.yaml"))


@pytest.mark.parametrize("path", INSTANCES, ids=lambda path: path.stem)
def test_required_contexts_is_listed_for_the_runtime(path: Path) -> None:
    document = yaml.safe_load(path.read_text())
    principals = document["databases"]["application"]["principals"]
    privileges = {
        privilege
        for grant in principals["omninode_runtime"]["grants"]
        if grant.get("schema") == "omninode_internal"
        and "required_contexts" in grant.get("objects", ())
        for privilege in grant["privileges"]
    }
    assert privileges == {"SELECT", "INSERT", "UPDATE"}
