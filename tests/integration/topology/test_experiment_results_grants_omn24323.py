# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The tenant projection writer may read and write the experiment results table on every profile (OMN-24323).

omnimarket's node_projection_experiment_result keeps one row per experiment arm and measurement time and the
tenant projection writer reads and writes it. The runtime refuses a writer whose principal holds no declared
grant for a table its contract names, and the omnimarket Event Chain Gate failed at collection with
``lacks declared read privileges: SELECT on table public.experiment_arm_results``. So every shipped profile
must grant the table, the vendored migrations must be the node's own, and the control below shows the check
reporting a profile that lacks the grant.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from omnibase_infra.topology import load_topology_profile
from omnibase_infra.topology.application_database import SUPPORTED_TOPOLOGY_PROFILES
from omnibase_infra.validation.omninode_internal_live_acl import declared_acl

pytestmark = pytest.mark.integration

_RUNTIME = "tenant_projection_writer"
_TABLES = ("experiment_arm_results",)
_VENDORED = (
    Path(__file__).resolve().parents[3]
    / "docker"
    / "migrations"
    / "forward"
    / "nodes"
    / "node_projection_experiment_result"
)


def _declared(profile: str, table: str) -> set[str]:
    grants = declared_acl(load_topology_profile(profile), schema="public").table_grants
    return {
        privilege
        for principal, relation, privilege in grants
        if principal == _RUNTIME and relation == table
    }


def _declared_from(grants: list[tuple[str, str, str]], table: str) -> set[str]:
    return {
        privilege
        for principal, relation, privilege in grants
        if principal == _RUNTIME and relation == table
    }


@pytest.mark.parametrize("profile", sorted(SUPPORTED_TOPOLOGY_PROFILES))
def test_the_tenant_projection_writer_may_read_and_write_the_experiment_results_table(
    profile: str,
) -> None:
    for table in _TABLES:
        assert _declared(profile, table) == {"SELECT", "INSERT", "UPDATE"}, (
            profile,
            table,
        )


def test_control_removing_the_grant_is_reported_as_missing() -> None:
    """Removing the experiment_arm_results grant makes the writer's read of it empty."""
    for profile in sorted(SUPPORTED_TOPOLOGY_PROFILES):
        grants = declared_acl(
            load_topology_profile(profile), schema="public"
        ).table_grants
        assert _declared(profile, "experiment_arm_results"), profile
        broken = [entry for entry in grants if entry[1] not in _TABLES]
        assert _declared_from(broken, "experiment_arm_results") == set(), profile


def test_the_four_experiment_result_migrations_are_vendored() -> None:
    assert sorted(path.name for path in _VENDORED.glob("*.sql")) == [
        "0000_create_experiment_arm_results.sql",
        "0001_grant_tenant_projection_writer_experiment_arm_results.sql",
        "0002_force_rls_experiment_arm_results.sql",
        "0003_enable_rls_experiment_arm_results.sql",
    ]


def test_experiment_result_0003_enables_row_level_security_with_its_own_policy() -> (
    None
):
    """OMN-24286: 0003 enables RLS and restates the policy it depends on (the sibling vendors it alone)."""
    text = (_VENDORED / "0003_enable_rls_experiment_arm_results.sql").read_text()
    assert "ALTER TABLE public.experiment_arm_results ENABLE ROW LEVEL SECURITY" in text
    assert "CREATE POLICY tenant_isolation ON public.experiment_arm_results" in text


def test_experiment_result_0003_is_declared_in_the_ledger_and_classified() -> None:
    """OMN-24286: the 0003 file has its application ledger row (with its sha256) and a migration class."""
    root = Path(__file__).resolve().parents[3]
    name = "0003_enable_rls_experiment_arm_results.sql"
    rows = [
        line.split("\t")
        for line in (
            root / "docker/migrations/forward/_ledger/application-migrations.tsv"
        )
        .read_text()
        .splitlines()
        if name in line
    ]
    assert len(rows) == 1
    assert rows[0][0] == f"nodes/node_projection_experiment_result/{name}"
    assert rows[0][-1] == hashlib.sha256((_VENDORED / name).read_bytes()).hexdigest()
    classes = (root / "config/migration_classes.yaml").read_text()
    assert (
        f"forward/nodes/node_projection_experiment_result/{name}: forward-only"
        in classes
    )
