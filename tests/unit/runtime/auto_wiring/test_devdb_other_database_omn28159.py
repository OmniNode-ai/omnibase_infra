# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28159: dev's database selection applies to the application database only.

Incident, 2026-12-22: with ONEX_APPLICATION_DATABASE_PHYSICAL_NAME=omnidash_analytics_dev
set for the whole runtime by the cloud dev overlay, cloud dev's main runtime failed every
boot from 12:29Z: "Auto-wiring failed for 1 contract(s): projection_infra_routing_decisions:
... ModelDeploymentDatabase ... Value error, ONEX_APP...". That contract's binding is on the
omnibase_infra database, and the selection was checked against it as if it named that
database. The cloud dev overlay leaves the contract unattached on dev until this lands.

Failure modes these tests catch:
- the selection is applied to a database it is not an alternate for, and the binding
  fails to resolve (the incident);
- the selection is applied to a database it is not an alternate for, and the binding
  attests the wrong name instead of failing;
- the fix loosens the application database: a typo there still fails closed.
"""

from __future__ import annotations

import pytest

from omnibase_infra.models.model_deployment_database import (
    DEPLOYMENT_PHYSICAL_DATABASE_ENV,
    ModelDeploymentDatabase,
)

pytestmark = pytest.mark.unit

_DEV = {DEPLOYMENT_PHYSICAL_DATABASE_ENV: "omnidash_analytics_dev"}


@pytest.mark.parametrize(
    "declared", ["omnibase_infra", "omninode_internal", "omnibase_cloud"]
)
def test_dev_selection_leaves_another_database_its_own_name(declared: str) -> None:
    assert (
        ModelDeploymentDatabase.from_environ(declared, _DEV).physical_name == declared
    )


def test_dev_selection_still_names_the_application_database() -> None:
    resolved = ModelDeploymentDatabase.from_environ("omnidash_analytics", _DEV)
    assert resolved.physical_name == "omnidash_analytics_dev"


@pytest.mark.parametrize("selection", ["omnidash_analytics_typo", "omnibase_infra"])
def test_unlisted_selection_still_fails_on_the_application_database(
    selection: str,
) -> None:
    with pytest.raises(ValueError, match=DEPLOYMENT_PHYSICAL_DATABASE_ENV):
        ModelDeploymentDatabase.from_environ(
            "omnidash_analytics", {DEPLOYMENT_PHYSICAL_DATABASE_ENV: selection}
        )
