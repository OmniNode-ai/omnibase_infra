# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The tenant projection writer may write public.agent_messages on every profile (OMN-26677).

omnimarket's node_projection_agent_message declares ``agent_messages`` in
``db_io.db_tables`` with ``access: write`` against the application database and
writes it as ``tenant_projection_writer``. Auto-wiring refuses a projection
writer whose principal holds no declared grant for a table its contract names,
so every shipped topology instance and rendered catalog must grant the table,
and the vendored migrations must be the node's own with ledger rows.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
_INSTANCE_DIR = _ROOT / "src" / "omnibase_infra" / "topology" / "instances"
_CATALOG_DIR = _ROOT / "docker" / "catalog" / "database-topology"
_VENDORED = (
    _ROOT
    / "docker"
    / "migrations"
    / "forward"
    / "nodes"
    / "node_projection_agent_message"
)
_LEDGER = (
    _ROOT
    / "docker"
    / "migrations"
    / "forward"
    / "_ledger"
    / "application-migrations.tsv"
)
_BRIDGES = _ROOT / "src" / "omnibase_infra" / "topology" / "vendored_table_bridges.yaml"
_EXPIRY_TEST = (
    _ROOT / "tests" / "ci" / "test_supplemental_declaration_expiry_omn18863.py"
)
_PRINCIPAL = "tenant_projection_writer"
_TABLE = "agent_messages"
_WRITE = {"INSERT", "SELECT", "UPDATE"}
_EXPECTED_SHAS: dict[str, str] = {
    "0000_create_agent_messages.sql": (
        "e339df714fec029b6185a24e052b219bc7e522afc43c096a54b31e3a61d2f4bf"
    ),
    "0001_grant_tenant_projection_writer_agent_messages.sql": (
        "b56404ef7c75afcd0f917b3bb3b7b06ad633c486ce17d24f5e95f0fe5c921291"
    ),
}
_INSTANCES = tuple(sorted(p.stem for p in _INSTANCE_DIR.glob("*.yaml")))
_CATALOGS = tuple(sorted(p.stem for p in _CATALOG_DIR.glob("*.yaml")))


def _writer_privileges(document: dict[str, Any], table: str = _TABLE) -> set[str]:
    privileges: set[str] = set()
    for database in document["databases"].values():
        principal = database.get("principals", {}).get(_PRINCIPAL)
        if principal is None:
            continue
        for grant in principal["grants"]:
            if (
                grant["object_type"] == "TABLE"
                and grant.get("schema") == "public"
                and table in grant.get("objects", [])
            ):
                privileges.update(grant["privileges"])
    return privileges


def _load(path: Path) -> dict[str, Any]:
    return cast("dict[str, Any]", yaml.safe_load(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("instance", _INSTANCES)
def test_the_writer_may_read_and_write_agent_messages_in_every_instance(
    instance: str,
) -> None:
    document = _load(_INSTANCE_DIR / f"{instance}.yaml")
    assert _writer_privileges(document) == _WRITE


@pytest.mark.parametrize("catalog", _CATALOGS)
def test_the_writer_may_read_and_write_agent_messages_in_every_catalog(
    catalog: str,
) -> None:
    document = _load(_CATALOG_DIR / f"{catalog}.yaml")
    assert _writer_privileges(document) == _WRITE


def test_the_writer_cannot_delete_agent_messages_rows() -> None:
    for instance in _INSTANCES:
        document = _load(_INSTANCE_DIR / f"{instance}.yaml")
        assert "DELETE" not in _writer_privileges(document), instance


def test_control_a_table_no_grant_names_reads_as_empty() -> None:
    """The reader is not vacuous: a table no grant names yields no privilege."""
    for instance in _INSTANCES:
        document = _load(_INSTANCE_DIR / f"{instance}.yaml")
        assert _writer_privileges(document), instance
        assert _writer_privileges(document, "agent_messages_not_a_table") == set()


def test_both_agent_message_migrations_are_vendored() -> None:
    assert sorted(path.name for path in _VENDORED.glob("*.sql")) == sorted(
        _EXPECTED_SHAS
    )


def test_vendored_migrations_match_omnimarket_and_ledger() -> None:
    rows = [
        line.split("\t")
        for line in _LEDGER.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for filename, expected in _EXPECTED_SHAS.items():
        actual = hashlib.sha256((_VENDORED / filename).read_bytes()).hexdigest()
        assert actual == expected, (filename, actual)
        key = f"nodes/node_projection_agent_message/{filename}"
        matching = [row for row in rows if row and row[0] == key]
        assert len(matching) == 1, (filename, matching)
        assert matching[0][5] == expected, (filename, matching[0])


def test_vendored_table_bridge_entry_exists() -> None:
    entries = cast("list[dict[str, Any]]", _load_list(_BRIDGES))
    assert any(
        entry.get("node") == "node_projection_agent_message"
        and entry.get("create") == "0000_create_agent_messages.sql"
        and entry.get("prefix") == ""
        and entry.get("tables") == [_TABLE]
        for entry in entries
    ), entries


def test_supplemental_declaration_expiry_lists_agent_messages() -> None:
    assert f'"{_TABLE}":' in _EXPIRY_TEST.read_text(encoding="utf-8")


def _load_list(path: Path) -> list[Any]:
    raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, list) else []


def test_grant_migration_has_no_dynamic_sql() -> None:
    """The application database SQL gate refuses EXECUTE whose targets it cannot read."""
    text = (
        _VENDORED / "0001_grant_tenant_projection_writer_agent_messages.sql"
    ).read_text(encoding="utf-8")
    assert "EXECUTE" not in text.upper()
    assert (
        "GRANT USAGE ON SEQUENCE public.agent_messages_projection_cursor_seq "
        "TO tenant_projection_writer;"
    ) in text
