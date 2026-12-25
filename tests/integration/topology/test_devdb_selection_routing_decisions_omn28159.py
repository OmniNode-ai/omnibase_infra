# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Dev's database selection leaves the infra routing decisions binding alone (OMN-28159).

Incident, 2026-12-22 from 12:29Z: cloud dev sets the application database selection for
the whole runtime, and the main runtime failed every boot resolving the
infra_routing_decisions table, whose binding is on the omnibase_infra database. This
drives that table through the real shipped topology profiles with the selection set.
"""

import pytest

from omnibase_infra.models.model_deployment_database import (
    DEPLOYMENT_PHYSICAL_DATABASE_ALTERNATES,
    DEPLOYMENT_PHYSICAL_DATABASE_ENV,
    ModelDeploymentDatabase,
)
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    _resolve_projection_database_target,
)
from omnibase_infra.topology import load_topology_profile
from omnibase_infra.topology.application_database import TOPOLOGY_PROFILE_INSTANCE_MAP
from omnibase_infra.topology.table_grant_derivation import STATE_IO_TABLE_DECLARATIONS

pytestmark = pytest.mark.integration

_DEV_DATABASE = "omnidash_analytics_dev"
_PROFILES = tuple(sorted(set(TOPOLOGY_PROFILE_INSTANCE_MAP.values())))


@pytest.fixture
def dev_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DEPLOYMENT_PHYSICAL_DATABASE_ENV, _DEV_DATABASE)


@pytest.mark.usefixtures("dev_selection")
@pytest.mark.parametrize("profile", _PROFILES)
def test_routing_decisions_resolves_on_its_own_database_under_dev_selection(
    profile: str,
) -> None:
    topology = load_topology_profile(profile)
    (declaration,) = (
        d
        for d in STATE_IO_TABLE_DECLARATIONS
        if d.table.name == "infra_routing_decisions"
    )
    target = _resolve_projection_database_target((declaration.table,), topology)
    assert target.database_refs == ("omnibase_infra",)
    assert (
        target.physical_database == topology.databases["omnibase_infra"].physical_name
    )


@pytest.mark.usefixtures("dev_selection")
@pytest.mark.parametrize("profile", _PROFILES)
def test_dev_selection_still_names_the_application_database(profile: str) -> None:
    application = load_topology_profile(profile).databases["application"]
    assert (
        _DEV_DATABASE
        in DEPLOYMENT_PHYSICAL_DATABASE_ALTERNATES[application.physical_name]
    )
    resolved = ModelDeploymentDatabase.resolve(application.physical_name)
    assert resolved == _DEV_DATABASE
