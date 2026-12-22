# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The main runtime's start read works on production's profile as on staging's (OMN-28185).

At start the main runtime resolves the binding of the provider quota table
(OMN-20154): it loads the topology of its profile, maps the declared table to
``tenant_projection`` and resolves the address. This drives those real parts
together. Only the secret store is replaced, and the environment holds a wrong
address on purpose: production must neither need the variable nor read it.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from pydantic import SecretStr

from omnibase_core.models.contracts.subcontracts.model_db_table_declaration import (
    ModelDbTableDeclaration,
)
from omnibase_infra.runtime.auto_wiring.standalone_projection_bindings import (
    resolve_standalone_projection_bindings,
)
from omnibase_infra.topology import (
    SUPPORTED_TOPOLOGY_PROFILES,
    load_topology_profile,
)

pytestmark = pytest.mark.integration

_NAME = "database.tenant_projection.dsn"
_CLOUD_PROFILES = sorted(
    p for p in SUPPORTED_TOPOLOGY_PROFILES if p.startswith("onex-")
)
_QUOTA_TABLE = ModelDbTableDeclaration(
    name="provider_quota_state",
    database_ref="application",
    schema="public",
    migration="0000_create_provider_quota_state.sql",
    access="read",
    role="provider_quota_state",
)


class _Store:
    def __init__(self, held: dict[str, str]) -> None:
        self._held = held

    def get_secret(self, logical_name: str, required: bool = True) -> SecretStr | None:
        value = self._held.get(logical_name)
        return None if value is None else SecretStr(value)


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMNINODE_INTERNAL_DB_URL", "postgresql://internal@host/db")
    monkeypatch.setenv("ONEX_TENANT_DB_URL", "postgresql://wrong@host/db")


@pytest.mark.parametrize("profile", _CLOUD_PROFILES)
def test_the_address_comes_from_the_store(profile: str) -> None:
    resolved = resolve_standalone_projection_bindings(
        (_QUOTA_TABLE,),
        load_topology_profile(profile),
        secret_resolver=cast("Any", _Store({_NAME: "postgresql://store@host/db"})),
    )
    binding = resolved.bindings[resolved.read_binding_for("provider_quota_state")]
    assert binding.principal == "tenant_projection_writer"
    assert binding.dsn.get_secret_value() == "postgresql://store@host/db"


@pytest.mark.parametrize("profile", _CLOUD_PROFILES)
def test_a_store_without_the_key_is_refused_by_name(profile: str) -> None:
    with pytest.raises(ValueError, match=_NAME):
        resolve_standalone_projection_bindings(
            (_QUOTA_TABLE,),
            load_topology_profile(profile),
            secret_resolver=cast("Any", _Store({})),
        )
