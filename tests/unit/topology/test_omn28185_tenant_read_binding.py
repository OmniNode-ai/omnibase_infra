# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A tenant-table read binds to a login that may SELECT and not write (OMN-28185).

The staging and production topologies declare ``tenant_read`` beside the writer
binding ``tenant_projection``. Its address comes from the secret store by name.
"""

from __future__ import annotations

from typing import cast

import pytest
from pydantic import SecretStr

from omnibase_core.enums.enum_database_grant_object_type import (
    EnumDatabaseGrantObjectType,
)
from omnibase_core.enums.enum_database_privilege import EnumDatabasePrivilege
from omnibase_core.models.contracts.subcontracts.model_db_table_declaration import (
    ModelDbTableDeclaration,
)
from omnibase_infra.runtime.auto_wiring.standalone_projection_bindings import (
    resolve_standalone_projection_bindings,
)
from omnibase_infra.runtime.secret_resolver import SecretResolver
from omnibase_infra.topology import load_environment_topology

pytestmark = pytest.mark.unit

_DEPLOYED = ("onex-dev", "onex-prod")
_READER = "tenant_projection_reader"
_WRITER = "tenant_projection_writer"
_SECRET_REF = "database.tenant_read.dsn"


class _Resolver:
    def get_secret(self, logical_name: str, required: bool = True) -> SecretStr:
        return SecretStr(f"postgresql://stub/{logical_name}")


def _table(name: str, access: str) -> ModelDbTableDeclaration:
    return ModelDbTableDeclaration(
        name=name,
        database_ref="application",
        schema="public",
        migration=f"{name}.sql",
        access=access,
        role=name,
    )


@pytest.fixture(autouse=True)
def _dsn_envs(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ONEX_TENANT_DB_URL", "OMNINODE_INTERNAL_DB_URL"):
        monkeypatch.setenv(name, f"postgresql://stub/{name}")


@pytest.mark.parametrize("profile", _DEPLOYED)
def test_tenant_read_binding_of_provider_quota_state_uses_the_reader(
    profile: str,
) -> None:
    bindings = resolve_standalone_projection_bindings(
        (_table("provider_quota_state", "read"),),
        load_environment_topology(profile, None),
        secret_resolver=cast("SecretResolver", _Resolver()),
    )
    read = bindings.bindings[bindings.read_binding_for("provider_quota_state")]
    assert read.principal == _READER
    assert read.dsn.get_secret_value() == f"postgresql://stub/{_SECRET_REF}"


@pytest.mark.parametrize("profile", _DEPLOYED)
def test_tenant_read_binding_leaves_writes_on_the_writer(profile: str) -> None:
    bindings = resolve_standalone_projection_bindings(
        (_table("provider_quota_state", "read_write"),),
        load_environment_topology(profile, None),
        secret_resolver=cast("SecretResolver", _Resolver()),
    )
    for ref in (
        bindings.write_binding_for("provider_quota_state"),
        bindings.read_binding_for("provider_quota_state"),
    ):
        assert bindings.bindings[ref].principal == _WRITER


@pytest.mark.parametrize("profile", _DEPLOYED)
def test_tenant_read_binding_principal_may_select_and_not_write(profile: str) -> None:
    database = load_environment_topology(profile, None).databases["application"]
    binding = database.bindings["tenant_read"]
    assert (binding.principal, binding.secret_ref, binding.dsn_env) == (
        _READER,
        _SECRET_REF,
        None,
    )
    principal = database.principals[_READER]
    assert principal.login
    assert not principal.bypass_rls
    assert {
        privilege
        for grant in principal.grants
        if grant.object_type is EnumDatabaseGrantObjectType.TABLE
        for privilege in grant.privileges
    } == {EnumDatabasePrivilege.SELECT}


def test_tenant_read_binding_is_not_declared_for_compose_lanes() -> None:
    topology = load_environment_topology("local", None)
    assert "tenant_read" not in topology.databases["application"].bindings
    bindings = resolve_standalone_projection_bindings(
        (_table("provider_quota_state", "read"),), topology
    )
    ref = bindings.read_binding_for("provider_quota_state")
    assert bindings.bindings[ref].principal == _WRITER
