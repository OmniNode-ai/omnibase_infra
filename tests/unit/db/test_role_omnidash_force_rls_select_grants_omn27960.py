# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27960: the analytics role reads every FORCE row level security table.

The C19 tenant-attribution probe reads each FORCE-RLS relation of
``omnidash_analytics`` as ``role_omnidash`` (``scripts/probe_tenant_attribution.py``
in the chain workflow repository: CROSS_TENANT_READ and UNSCOPED_READ). On cloud dev that role
held SELECT on none of them, so both legs read CONTROL_FAILED (run
50553362081). One node migration grants SELECT, and only SELECT, on exactly the
tables whose final state in the migration stream is FORCE ROW LEVEL SECURITY.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[3]
_FORWARD = _REPO / "docker" / "migrations" / "forward"
_NODES = _FORWARD / "nodes"
_NODE = "node_savings_estimation_compute"
_FILE = "0003_grant_role_omnidash_force_rls_select_omn27960.sql"
_PATH = _NODES / _NODE / _FILE
_LEDGER = _FORWARD / "_ledger" / "application-migrations.tsv"
_CLASSES = _REPO / "config" / "migration_classes.yaml"

_FORCE = re.compile(
    r"^\s*ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?(?:public\.)?([a-z_0-9]+)"
    r"\s+(NO\s+)?FORCE\s+ROW\s+LEVEL\s+SECURITY\s*;",
    re.IGNORECASE,
)


def _executable(path: Path) -> list[str]:
    return [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("--")
    ]


def _final_force_set() -> set[str]:
    """Tables whose last FORCE / NO FORCE statement, in stream order, is FORCE."""
    state: dict[str, bool] = {}
    for path in sorted(_NODES.glob("*/*.sql"), key=lambda p: (p.parent.name, p.name)):
        if path == _PATH:
            continue
        for line in _executable(path):
            match = _FORCE.match(line)
            if match:
                state[match.group(1)] = match.group(2) is None
    return {table for table, forced in state.items() if forced}


def _granted(principal: str) -> set[str]:
    text = "\n".join(_executable(_PATH))
    return set(
        re.findall(rf"GRANT SELECT ON public\.([a-z_0-9]+) TO {principal};", text)
    )


def test_the_migration_file_exists() -> None:
    assert _PATH.is_file()


def test_the_force_set_read_from_the_stream_is_not_empty() -> None:
    """Positive control: the derivation finds the tables it is meant to find."""
    force = _final_force_set()
    assert {"delegation_events", "hook_events", "usage_by_model_day"} <= force
    assert "node_service_registry" not in force  # 0004 NO FORCE, 0007 drops posture


def test_it_grants_role_omnidash_select_on_exactly_the_force_rls_tables() -> None:
    assert _granted("role_omnidash") == _final_force_set()


def test_the_fallback_principal_gets_the_same_set() -> None:
    assert _granted("CURRENT_USER") == _final_force_set()


def test_role_omnidash_select_is_resolved_not_assumed() -> None:
    statements = "\n".join(_executable(_PATH))
    assert "FROM pg_catalog.pg_roles WHERE rolname = 'role_omnidash'" in statements
    assert "target_role := current_user" in statements
    assert "EXECUTE" not in statements


def test_role_omnidash_select_grants_nothing_beyond_select() -> None:
    grants = [
        line.strip().upper()
        for line in _executable(_PATH)
        if line.strip().upper().startswith("GRANT")
    ]
    assert grants
    for grant in grants:
        assert grant.startswith(
            ("GRANT SELECT ON PUBLIC.", "GRANT USAGE ON SCHEMA PUBLIC")
        ), grant
    sql = " ".join(_executable(_PATH)).upper()
    for forbidden in (
        "INSERT",
        "UPDATE",
        "DELETE",
        "TRUNCATE",
        "ALL PRIVILEGES",
        "WITH GRANT",
        "REVOKE",
    ):
        assert forbidden not in sql, forbidden


def test_role_omnidash_select_is_read_back_from_the_catalog() -> None:
    statements = "\n".join(_executable(_PATH))
    assert "information_schema.role_table_grants" in statements
    assert "AND grantee = target_role" in statements
    assert "RAISE EXCEPTION" in _PATH.read_text(encoding="utf-8")


def test_role_omnidash_select_migration_is_classed_forward_only() -> None:
    assert f"forward/nodes/{_NODE}/{_FILE}: forward-only" in _CLASSES.read_text(
        encoding="utf-8"
    )


def test_role_omnidash_select_migration_is_declared_with_its_checksum() -> None:
    rows = {
        line.split("\t")[0]: line.split("\t")
        for line in _LEDGER.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    row = rows[f"nodes/{_NODE}/{_FILE}"]
    assert row[5] == hashlib.sha256(_PATH.read_bytes()).hexdigest()
