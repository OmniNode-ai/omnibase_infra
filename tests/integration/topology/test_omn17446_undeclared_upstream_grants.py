# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Grants the omnimarket contracts stopped declaring stay declared (OMN-17446).

The pinned contracts no longer name these two relations, while the vendored
migrations still grant them, so each keeps a declaration in this repository.
"""

from pathlib import Path

import pytest

from omnibase_infra.topology import load_topology_profile
from omnibase_infra.topology.application_database import TOPOLOGY_PROFILE_INSTANCE_MAP
from omnibase_infra.topology.table_grant_derivation import (
    LEGACY_MIGRATION_TABLE_DECLARATIONS,
    derive_table_grants,
)

pytestmark = pytest.mark.integration

_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "profile", tuple(sorted(set(TOPOLOGY_PROFILE_INSTANCE_MAP.values())))
)
@pytest.mark.parametrize(
    ("relation", "principal", "schema", "access", "role"),
    [
        (
            "llm_delegation_daily_projection",
            "omninode_runtime",
            "omninode_internal",
            "read_write",
            "projection",
        ),
        (
            "llm_cost_aggregates",
            "tenant_projection_writer",
            "public",
            "write",
            "cost_summary",
        ),
    ],
)
def test_the_declaration_derives_the_shipped_grant(
    profile: str,
    relation: str,
    principal: str,
    schema: str,
    access: str,
    role: str,
) -> None:
    (declaration,) = (
        d for d in LEGACY_MIGRATION_TABLE_DECLARATIONS if d.table.name == relation
    )
    assert declaration.table.database_ref == "application"
    assert declaration.table.schema == schema
    assert declaration.table.access == access
    assert declaration.table.role == role
    assert (_ROOT / declaration.table.migration).is_file()

    topology = load_topology_profile(profile)
    derived = derive_table_grants(topology, (declaration,), database_ref="application")

    assert not derived.unmappable
    assert set(derived.grants) == {principal}
    (grant,) = derived.grants[principal]
    shipped = tuple(
        g
        for g in topology.databases["application"].principals[principal].grants
        if relation in g.objects
    )
    assert len(shipped) == 1
    assert shipped[0].schema == grant.schema
    assert set(shipped[0].privileges) == set(grant.privileges)
