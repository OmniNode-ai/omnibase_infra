# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28328: the runner carries the table of second-worker criterion readings.

The vendored file is declared with its digest and class, every shipped topology
profile declares exactly the privileges the file grants omninode_runtime, the
runtime's own wiring check accepts the table as an ``access: write`` target, and
the file refuses a malformed hash or verdict and grants no DELETE.

A second file adds the columns for the control of a reading, the reason of a
refused one and a contradiction. Its live proofs need a throwaway PostgreSQL
and carry the ``ephemeral_pg`` marker.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path

import psycopg2
import pytest
import yaml
from psycopg2 import sql

from omnibase_core.models.contracts.subcontracts.model_db_table_declaration import (
    ModelDbTableDeclaration,
)
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    _resolve_projection_database_target,
)
from omnibase_infra.topology import load_topology_profile
from tests.integration.migrations.conftest import (
    EphemeralPostgres,
    ephemeral_postgres,
)

__all__ = ["ephemeral_postgres"]

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
FORWARD = REPO / "docker" / "migrations" / "forward"
TABLE = "criterion_readings"
NAME = f"nodes/node_projection_criterion_reading/0000_create_{TABLE}.sql"
CONTROL_NAME = (
    "nodes/node_projection_criterion_reading/0001_add_control_and_contradiction.sql"
)
CONTROL_COLUMNS = {
    "control_command": "text",
    "control_line": "text",
    "refusal": "text",
    "contradicted_by": "jsonb",
}
VERDICTS = ("met", "not_met", "could_not_read")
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


def _control_statements() -> str:
    return re.sub(r"--[^\n]*", "", (FORWARD / CONTROL_NAME).read_text())


def test_control_columns_file_is_declared_with_its_digest_and_class() -> None:
    body = (FORWARD / CONTROL_NAME).read_bytes()
    ledger = (FORWARD / "_ledger" / "application-migrations.tsv").read_text()
    (row,) = [
        line for line in ledger.splitlines() if line.startswith(CONTROL_NAME + "\t")
    ]
    assert row.split("\t")[-1] == hashlib.sha256(body).hexdigest()
    classes = (REPO / "config" / "migration_classes.yaml").read_text()
    assert f"  forward/{CONTROL_NAME}: forward-only" in classes


def test_control_columns_grant_nothing_and_neither_file_grants_delete() -> None:
    assert not re.search(r"\bGRANT\b", _control_statements())
    for statements in (_statements(), _control_statements()):
        for grant in re.findall(r"\bGRANT\b[^;]*;", statements):
            assert not re.search(r"\b(DELETE|TRUNCATE|ALL)\b", grant)


def _run(
    cluster: EphemeralPostgres, statement: str, params: tuple[object, ...] = ()
) -> list[tuple[object, ...]]:
    conn = cluster.connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(statement, params or None)
            return list(cur.fetchall()) if cur.description else []
    finally:
        conn.close()


def _apply(cluster: EphemeralPostgres, name: str) -> None:
    result = cluster.psql("-v", "ON_ERROR_STOP=1", "-f", str(FORWARD / name))
    assert result.returncode == 0, result.stderr


def _insert(cluster: EphemeralPostgres, verdict: str, **columns: object) -> str:
    """Store one reading the way a writer of the 0000 columns does."""
    correlation_id = str(uuid.uuid4())
    row: dict[str, object] = {
        "ticket_id": "OMN-28328",
        "criterion_label": "AC7",
        "correlation_id": correlation_id,
        "criterion_hash": "a" * 64,
        "verdict": verdict,
        "revisions": json.dumps([{"repository": "r", "commit": "b" * 40}]),
        "running_path": "p",
        "running_line": "l",
        "command": "c",
        "expected": json.dumps({"kind": "contains", "value": "v"}),
        "read_at": "2026-01-02T00:00:00Z",
        "reader_lane": "lane",
        "reader_run": "run",
        "reader_started_at": "2026-01-01T00:00:00Z",
        "projected_at": "2026-01-02T00:00:00Z",
        **columns,
    }
    conn = cluster.connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
                    sql.Identifier("omninode_internal", TABLE),
                    sql.SQL(", ").join(map(sql.Identifier, row)),
                    sql.SQL(", ").join(sql.Placeholder() * len(row)),
                ),
                tuple(row.values()),
            )
    finally:
        conn.close()
    return correlation_id


@pytest.fixture
def cluster(ephemeral_postgres: EphemeralPostgres) -> EphemeralPostgres:
    """A throwaway database holding the table as the 0000 file leaves it."""
    _run(ephemeral_postgres, "CREATE ROLE omninode_runtime LOGIN")
    _run(ephemeral_postgres, "CREATE SCHEMA omninode_internal")
    _apply(ephemeral_postgres, NAME)
    return ephemeral_postgres


def _columns(cluster: EphemeralPostgres) -> dict[str, tuple[str, str, object]]:
    rows = _run(
        cluster,
        "SELECT column_name, data_type, is_nullable, column_default "
        "FROM information_schema.columns "
        "WHERE table_schema = 'omninode_internal' AND table_name = %s",
        (TABLE,),
    )
    return {str(r[0]): (str(r[1]), str(r[2]), r[3]) for r in rows}


@pytest.mark.ephemeral_pg
@pytest.mark.timeout(600)
def test_control_columns_apply_twice_to_an_empty_table(
    cluster: EphemeralPostgres,
) -> None:
    _apply(cluster, CONTROL_NAME)
    first = _columns(cluster)
    _apply(cluster, CONTROL_NAME)

    assert _columns(cluster) == first
    assert {n: first[n] for n in CONTROL_COLUMNS} == {
        name: (kind, "YES", None) for name, kind in CONTROL_COLUMNS.items()
    }


@pytest.mark.ephemeral_pg
@pytest.mark.timeout(600)
def test_control_columns_are_empty_for_every_row_stored_before(
    cluster: EphemeralPostgres,
) -> None:
    stored = {_insert(cluster, verdict): verdict for verdict in VERDICTS}
    _apply(cluster, CONTROL_NAME)
    _apply(cluster, CONTROL_NAME)

    rows = _run(
        cluster,
        "SELECT correlation_id::text, verdict, control_command, control_line, "
        "refusal, contradicted_by FROM omninode_internal.criterion_readings",
    )
    assert {r[0]: r[1] for r in rows} == stored
    assert [r[2:] for r in rows] == [(None, None, None, None)] * len(VERDICTS)


@pytest.mark.ephemeral_pg
@pytest.mark.timeout(600)
def test_control_columns_accept_a_whole_reading(cluster: EphemeralPostgres) -> None:
    _apply(cluster, CONTROL_NAME)

    _insert(cluster, "met", control_command="c", control_line="l")
    _insert(cluster, "not_met", refusal="no control")
    _insert(cluster, "could_not_read", refusal="no control")
    _insert(cluster, "met", contradicted_by=json.dumps({"verdict": "not_met"}))


@pytest.mark.ephemeral_pg
@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    ("columns", "constraint"),
    [
        ({"control_command": "c"}, "criterion_readings_control_whole"),
        ({"control_line": "l"}, "criterion_readings_control_whole"),
        (
            {"control_command": "", "control_line": "l"},
            "criterion_readings_control_whole",
        ),
        (
            {"control_command": "c", "control_line": " \t\n"},
            "criterion_readings_control_whole",
        ),
        (
            {"control_command": "", "control_line": ""},
            "criterion_readings_control_whole",
        ),
        ({"refusal": "r"}, "criterion_readings_refusal_not_on_met"),
        (
            {"verdict": "not_met", "refusal": "  "},
            "criterion_readings_refusal_not_on_met",
        ),
        ({"contradicted_by": "[]"}, "criterion_readings_contradiction_is_object"),
        ({"contradicted_by": "null"}, "criterion_readings_contradiction_is_object"),
    ],
)
def test_control_columns_refuse_by_name(
    cluster: EphemeralPostgres, columns: dict[str, str], constraint: str
) -> None:
    _apply(cluster, CONTROL_NAME)
    values = {"verdict": "met", **columns}

    with pytest.raises(psycopg2.errors.CheckViolation) as refused:
        _insert(cluster, values.pop("verdict"), **values)

    assert refused.value.diag.constraint_name == constraint


@pytest.mark.ephemeral_pg
@pytest.mark.timeout(600)
def test_control_columns_leave_the_runtime_without_delete(
    cluster: EphemeralPostgres,
) -> None:
    _apply(cluster, CONTROL_NAME)
    (held,) = _run(
        cluster,
        "SELECT "
        + ", ".join(
            f"has_table_privilege('omninode_runtime', "
            f"'omninode_internal.{TABLE}', '{privilege}')"
            for privilege in ("SELECT", "INSERT", "UPDATE", "DELETE", "TRUNCATE")
        ),
    )
    assert held == (True, True, True, False, False)
