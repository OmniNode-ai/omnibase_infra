# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime role may read and write the ticket hand-edit tables on every profile (OMN-23776).

omnimarket's node_ticket_hand_edit_alarm_effect keeps the newest hand-edit
write (or adoption) per ticket in ``omninode_internal.ticket_hand_edit_written``,
its read cursor in ``ticket_hand_edit_cursor`` and the open hand-edit findings
in ``ticket_hand_edit_open_findings`` as ``omninode_runtime``. The schema
grant already exists; the tables carry no grant, so the Event Chain Gate
refuses the node. Every shipped profile grants the three tables SELECT,
INSERT and UPDATE to the runtime role alone, never DELETE (a written row is
replaced and a finding is closed, never removed) and never to any other
principal.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from omnibase_infra.topology import load_topology_profile
from omnibase_infra.topology.application_database import SUPPORTED_TOPOLOGY_PROFILES
from omnibase_infra.validation.omninode_internal_live_acl import declared_acl

pytestmark = pytest.mark.unit

_RUNTIME = "omninode_runtime"
_TABLES = (
    "ticket_hand_edit_written",
    "ticket_hand_edit_cursor",
    "ticket_hand_edit_open_findings",
)


def _grants(profile: str) -> list[tuple[str, str, str]]:
    return list(declared_acl(load_topology_profile(profile)).table_grants)


def _declared(
    grants: list[tuple[str, str, str]], principal: str, table: str
) -> set[str]:
    return {p for who, rel, p in grants if who == principal and rel == table}


@pytest.mark.parametrize("table", _TABLES)
@pytest.mark.parametrize("profile", sorted(SUPPORTED_TOPOLOGY_PROFILES))
def test_the_runtime_role_may_read_and_write_each_ticket_hand_edit_table(
    profile: str,
    table: str,
) -> None:
    assert _declared(_grants(profile), _RUNTIME, table) == {
        "SELECT",
        "INSERT",
        "UPDATE",
    }


@pytest.mark.parametrize("table", _TABLES)
@pytest.mark.parametrize("profile", sorted(SUPPORTED_TOPOLOGY_PROFILES))
def test_no_other_principal_holds_a_grant_on_the_table(
    profile: str, table: str
) -> None:
    others = {who for who, rel, _ in _grants(profile) if rel == table} - {_RUNTIME}
    assert others == set(), (profile, table)


@pytest.mark.parametrize("table", _TABLES)
@pytest.mark.parametrize("profile", sorted(SUPPORTED_TOPOLOGY_PROFILES))
def test_the_runtime_role_cannot_delete_ticket_hand_edit_rows(
    profile: str, table: str
) -> None:
    grants = _grants(profile)
    assert _declared(grants, _RUNTIME, table), (profile, table)  # positive control
    assert "DELETE" not in _declared(grants, _RUNTIME, table), (profile, table)


def test_control_removing_the_grant_is_reported_as_missing() -> None:
    for profile in sorted(SUPPORTED_TOPOLOGY_PROFILES):
        grants = _grants(profile)
        for table in _TABLES:
            assert _declared(grants, _RUNTIME, table), (profile, table)
            broken = [entry for entry in grants if entry[1] != table]
            assert _declared(broken, _RUNTIME, table) == set(), (profile, table)


_VENDORED = (
    Path(__file__).resolve().parents[3]
    / "docker/migrations/forward/nodes/node_ticket_hand_edit_alarm_effect"
)
_LEDGER = (
    Path(__file__).resolve().parents[3]
    / "docker/migrations/forward/_ledger/application-migrations.tsv"
)
_EXPECTED_SHAS = {
    "0001_create_ticket_hand_edit_tables.sql": (
        "75c56b21df0c482d91c691cc6896cee8fb4528d6ed9369e4db7bc4f2ccdee2d7"
    ),
    "0002_grant_omninode_runtime_ticket_hand_edit_tables.sql": (
        "4fad771a3df6b850950e549ce0679b21654e402aee9ca5990d2a390aef11f1e3"
    ),
}


def test_both_ticket_hand_edit_migrations_are_vendored_with_their_ledger_rows() -> None:
    assert sorted(p.name for p in _VENDORED.glob("*.sql")) == sorted(_EXPECTED_SHAS)
    rows = [
        line.split("\t")
        for line in _LEDGER.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for name, sha in _EXPECTED_SHAS.items():
        assert hashlib.sha256((_VENDORED / name).read_bytes()).hexdigest() == sha
        matching = [
            r
            for r in rows
            if r[0] == f"nodes/node_ticket_hand_edit_alarm_effect/{name}"
        ]
        assert len(matching) == 1, name
        assert matching[0][5] == sha, name
