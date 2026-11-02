# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""tenant_projection_writer holds write on public.context_audit_events (OMN-21934).

The omnimarket node_projection_context_audit declares ``context_audit_events``
in ``db_io.db_tables`` with ``access: read_write`` against the application
database. The wiring validator requires SELECT, INSERT and UPDATE for the
tenant projection principal on every shipped topology instance.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from omnibase_infra.topology.table_grant_derivation import (
    LEGACY_MIGRATION_TABLE_DECLARATIONS,
)

_ROOT = Path(__file__).resolve().parents[3]
_INSTANCE_DIR = _ROOT / "src" / "omnibase_infra" / "topology" / "instances"
_CATALOG_DIR = _ROOT / "docker" / "catalog" / "database-topology"
_INSTANCES = tuple(sorted(path.stem for path in _INSTANCE_DIR.glob("*.yaml")))
_TABLE = "context_audit_events"
_WRITE = {"INSERT", "SELECT", "UPDATE"}


def _writer_table_privileges(instance: str) -> set[str]:
    document = yaml.safe_load(
        (_INSTANCE_DIR / f"{instance}.yaml").read_text(encoding="utf-8")
    )
    privileges: set[str] = set()
    for database in document["databases"].values():
        principal = database.get("principals", {}).get("tenant_projection_writer")
        if principal is None:
            continue
        for grant in principal["grants"]:
            if (
                grant["object_type"] == "TABLE"
                and grant.get("schema") == "public"
                and _TABLE in grant.get("objects", [])
            ):
                privileges.update(grant["privileges"])
    return privileges


@pytest.mark.unit
@pytest.mark.parametrize("instance", _INSTANCES)
def test_tenant_projection_writer_can_write_context_audit_events(
    instance: str,
) -> None:
    assert _writer_table_privileges(instance) == _WRITE


@pytest.mark.unit
@pytest.mark.parametrize("instance", _INSTANCES)
def test_the_rendered_catalog_carries_the_grant(instance: str) -> None:
    catalog = (_CATALOG_DIR / f"{instance}.yaml").read_text(encoding="utf-8")
    assert f"- {_TABLE}\n" in catalog


@pytest.mark.unit
def test_the_bridge_declaration_names_the_existing_table_migration() -> None:
    declarations = [
        d for d in LEGACY_MIGRATION_TABLE_DECLARATIONS if d.table.name == _TABLE
    ]
    assert len(declarations) == 1
    assert declarations[0].table.schema == "public"
    assert declarations[0].table.access == "read_write"
    migration = _ROOT / declarations[0].table.migration
    assert migration.is_file()
    assert f"CREATE TABLE IF NOT EXISTS public.{_TABLE}" in migration.read_text(
        encoding="utf-8"
    )
