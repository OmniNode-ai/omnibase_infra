# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28271: the runner carries the per-criterion verdict table and the runtime may write it.

The vendored file is declared with its digest and class, every shipped topology
profile declares exactly the privileges the file grants omninode_runtime, and
the runtime's own wiring check accepts the table as an ``access: write`` target.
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
TABLE = "dod_verify_criterion_verdicts"
NAME = f"nodes/node_projection_dod_verdict/0005_create_{TABLE}.sql"
INSTANCES = tuple(
    sorted(
        p.stem for p in (REPO / "src/omnibase_infra/topology/instances").glob("*.yaml")
    )
)
CATALOGS = tuple(
    sorted(p.stem for p in (REPO / "docker/catalog/database-topology").glob("*.yaml"))
)


def _granted_by_file() -> set[str]:
    body = (FORWARD / NAME).read_text()
    (privileges,) = re.findall(
        rf"^GRANT ([A-Z, ]+) ON omninode_internal\.{TABLE} TO omninode_runtime;",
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


def test_the_vendored_file_is_declared_with_its_digest_and_class() -> None:
    body = (FORWARD / NAME).read_bytes()
    assert f"CREATE TABLE IF NOT EXISTS omninode_internal.{TABLE}".encode() in body
    ledger = (FORWARD / "_ledger" / "application-migrations.tsv").read_text()
    (row,) = [line for line in ledger.splitlines() if line.startswith(NAME + "\t")]
    assert row.split("\t")[-1] == hashlib.sha256(body).hexdigest()
    classes = (REPO / "config" / "migration_classes.yaml").read_text()
    assert f"  forward/{NAME}: expand-only" in classes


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
        migration=f"0005_create_{TABLE}.sql",
        access="write",
        role="dod_criterion_verdict",
    )
    target = _resolve_projection_database_target(
        [table], load_topology_profile(instance)
    )
    assert TABLE in [t.name for t in target.tables]
