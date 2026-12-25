# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28328: the runner carries the table of second-worker criterion readings.

The vendored file is declared with its digest and class, every shipped topology
profile declares exactly the privileges the file grants omninode_runtime, the
runtime's own wiring check accepts the table as an ``access: write`` target, and
the file refuses a malformed hash or verdict and grants no DELETE.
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
TABLE = "criterion_readings"
NAME = f"nodes/node_projection_criterion_reading/0000_create_{TABLE}.sql"
INSTANCES = tuple(
    sorted(
        p.stem for p in (REPO / "src/omnibase_infra/topology/instances").glob("*.yaml")
    )
)
CATALOGS = tuple(
    sorted(p.stem for p in (REPO / "docker/catalog/database-topology").glob("*.yaml"))
)


def _sql() -> str:
    return (FORWARD / NAME).read_text()


def _statements() -> str:
    return re.sub(r"--[^\n]*", "", _sql())


def _granted_by_file() -> set[str]:
    (privileges,) = re.findall(
        rf"^GRANT ([A-Z, ]+) ON omninode_internal\.{TABLE} TO omninode_runtime;",
        _sql(),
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


def test_criterion_readings_file_is_declared_with_its_digest_and_class() -> None:
    body = (FORWARD / NAME).read_bytes()
    assert f"CREATE TABLE IF NOT EXISTS omninode_internal.{TABLE}".encode() in body
    ledger = (FORWARD / "_ledger" / "application-migrations.tsv").read_text()
    (row,) = [line for line in ledger.splitlines() if line.startswith(NAME + "\t")]
    assert row.split("\t")[-1] == hashlib.sha256(body).hexdigest()
    classes = (REPO / "config" / "migration_classes.yaml").read_text()
    assert f"  forward/{NAME}: expand-only" in classes


def test_criterion_readings_keeps_every_reading_as_its_own_row() -> None:
    assert "PRIMARY KEY (ticket_id, criterion_label, correlation_id)" in _statements()


def test_criterion_readings_holds_the_bound_check_in_both_places() -> None:
    column = r"bound_check\s+TEXT\s+NOT\s+NULL\s+DEFAULT\s+''"
    assert re.search(rf"CREATE\s+TABLE\b[^;]*\b{column}\s*,", _statements())
    assert re.search(
        rf"ALTER\s+TABLE\s+omninode_internal\.{TABLE}\s+"
        rf"ADD\s+COLUMN\s+IF\s+NOT\s+EXISTS\s+{column}\s*;",
        _statements(),
    )


def test_criterion_readings_refuses_a_hash_that_is_not_64_hex() -> None:
    assert re.search(
        r"CONSTRAINT \w+\s+CHECK \(criterion_hash ~ '\^\[0-9a-f\]\{64\}\$'\)",
        _statements(),
    )


def test_criterion_readings_refuses_an_unknown_verdict() -> None:
    assert re.search(
        r"CONSTRAINT \w+\s+CHECK \(verdict IN "
        r"\('met', 'not_met', 'could_not_read'\)\)",
        _statements(),
    )


def test_criterion_readings_grants_the_runtime_no_delete() -> None:
    grants = re.findall(r"^\s*GRANT\b[^;]*;", _statements(), flags=re.MULTILINE)
    assert grants
    for grant in grants:
        assert not re.search(r"\b(DELETE|TRUNCATE|ALL)\b", grant)


@pytest.mark.parametrize(
    "path",
    [REPO / f"src/omnibase_infra/topology/instances/{n}.yaml" for n in INSTANCES]
    + [REPO / f"docker/catalog/database-topology/{n}.yaml" for n in CATALOGS],
    ids=lambda p: f"{p.parent.name}-{p.stem}",
)
def test_criterion_readings_rights_in_every_profile(path: Path) -> None:
    assert _declared(path) == _granted_by_file() == {"SELECT", "INSERT", "UPDATE"}


@pytest.mark.parametrize("instance", INSTANCES)
def test_criterion_readings_wires_as_a_write_target(instance: str) -> None:
    table = ModelDbTableDeclaration(
        name=TABLE,
        database_ref="application",
        schema="omninode_internal",
        migration=f"0000_create_{TABLE}.sql",
        access="write",
        role="criterion_reading",
    )
    target = _resolve_projection_database_target(
        [table], load_topology_profile(instance)
    )
    assert TABLE in [t.name for t in target.tables]
