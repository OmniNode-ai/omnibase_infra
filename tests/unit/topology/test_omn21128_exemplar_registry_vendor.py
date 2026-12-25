# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-21128: the runner carries the exemplar table and the runtime may write it.

The vendored files are declared with their digests and class, every shipped topology
profile declares exactly the privileges the grant file grants omninode_runtime, and
the runtime's own wiring check accepts the table as an ``access: read_write`` target.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest
import yaml

from omnibase_core.models.contracts.subcontracts.model_db_table_declaration import (
    ModelDbTableDeclaration,
)
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    _resolve_projection_database_target,
)
from omnibase_infra.topology import load_topology_profile

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
FORWARD = REPO / "docker" / "migrations" / "forward"
TABLE = "exemplar_registry"
CREATE_NAME = (
    "nodes/node_projection_exemplar_registry/0000_create_exemplar_registry.sql"
)
GRANT_NAME = "nodes/node_projection_exemplar_registry/0001_grant_omninode_runtime_exemplar_registry.sql"
EXPECTED_DIGESTS = {
    CREATE_NAME: "d4cc51bbc9c5712bc4f5d0295a6023f3fc033490083de11487b00e901bfbdce1",
    GRANT_NAME: "5ff7bc21fa4ebf7e30d6a49790080552e4b5c03dceb8ff2586ab219ea5a2e150",
}
INSTANCES = tuple(
    sorted(
        p.stem for p in (REPO / "src/omnibase_infra/topology/instances").glob("*.yaml")
    )
)
CATALOGS = tuple(
    sorted(p.stem for p in (REPO / "docker/catalog/database-topology").glob("*.yaml"))
)


def _granted_by_file() -> set[str]:
    body = (FORWARD / GRANT_NAME).read_text()
    (privileges,) = re.findall(
        rf"^GRANT\s+([A-Z, ]+)\s+ON\s+omninode_internal\.{TABLE}\s+TO\s+omninode_runtime;",
        body,
        flags=re.MULTILINE,
    )
    return {p.strip() for p in privileges.split(",")}


def _declared(path: Path) -> set[str]:
    database = yaml.safe_load(path.read_text())["databases"]["application"]
    return {
        privilege
        for grant in database["principals"]["omninode_runtime"]["grants"]
        if TABLE in grant.get("objects", ())
        for privilege in grant["privileges"]
    }


def test_the_vendored_files_are_declared_with_their_digest_and_class() -> None:
    ledger = (FORWARD / "_ledger" / "application-migrations.tsv").read_text()
    classes = (REPO / "config" / "migration_classes.yaml").read_text()
    for name, digest in EXPECTED_DIGESTS.items():
        path = FORWARD / name
        assert path.is_file()
        body = path.read_bytes()
        assert hashlib.sha256(body).hexdigest() == digest
        if name == CREATE_NAME:
            assert (
                f"CREATE TABLE IF NOT EXISTS omninode_internal.{TABLE}".encode() in body
            )
        (row,) = [line for line in ledger.splitlines() if line.startswith(name + "\t")]
        assert row.split("\t")[-1] == hashlib.sha256(body).hexdigest()
        assert f"  forward/{name}: expand-only" in classes


@pytest.mark.parametrize(
    "path",
    [REPO / f"src/omnibase_infra/topology/instances/{n}.yaml" for n in INSTANCES]
    + [REPO / f"docker/catalog/database-topology/{n}.yaml" for n in CATALOGS],
    ids=lambda p: f"{p.parent.name}-{p.stem}",
)
def test_every_profile_declares_what_the_file_grants(path: Path) -> None:
    assert _declared(path) == _granted_by_file() == {"SELECT", "INSERT", "UPDATE"}


@pytest.mark.parametrize("instance", INSTANCES)
def test_the_runtime_wires_the_table_as_a_write_target(instance: str) -> None:
    table = ModelDbTableDeclaration(
        name=TABLE,
        database_ref="application",
        schema="omninode_internal",
        migration="0000_create_exemplar_registry.sql",
        access="read_write",
        role="exemplar_registry",
    )
    target = _resolve_projection_database_target(
        [table], load_topology_profile(instance)
    )
    assert TABLE in [t.name for t in target.tables]
