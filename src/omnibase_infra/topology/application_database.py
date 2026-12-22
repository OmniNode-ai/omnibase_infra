# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Authoritative application-database topology loading and parity validation.

The checked-in ``instances/*.yaml`` files are the only platform authority used by
this module. Host-local ``~/.omnibase/topology.yaml`` is deliberately not searched:
local setup may render a projection there, but it cannot override platform truth.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from types import MappingProxyType
from typing import cast

import yaml

from omnibase_core.enums.enum_database_schema_domain import EnumDatabaseSchemaDomain
from omnibase_core.models.core import ModelDeploymentTopology
from omnibase_infra.docker.catalog.resolver import _load_manifest
from omnibase_infra.runtime.models.model_runtime_policy_contract import (
    ModelRuntimePolicyContract,
)
from omnibase_infra.topology.models import (
    ModelApplicationDatabaseTopologyProfile,
    ModelApplicationDatabaseTopologyProfileCatalog,
    ModelDockerDatabaseConsumerCatalog,
)

APPLICATION_DATABASE_REF = "application"
APPLICATION_DATABASE_PHYSICAL_NAME = "omnidash_analytics"

# OMN-15655 AC-2. ADR-0027 unified the tenant/internal *application* pair into
# one physical database and explicitly left "identity-plane and independently
# service-owned databases ... separate". omniintelligence is one of those: its
# own physical database, its own migration runner, its own DSN key
# (knowledge-base:reference/omnibase-infra-per-service-database-url-contract.md). It is declared here so a node contract
# that names ``database_ref: omniintelligence`` resolves through the same typed
# authority as an application relation instead of hard-failing strict-mode
# auto-wiring at boot.
OMNIINTELLIGENCE_DATABASE_REF = "omniintelligence"
OMNIINTELLIGENCE_DATABASE_PHYSICAL_NAME = "omniintelligence"
_OMNIINTELLIGENCE_SCHEMAS = {"public": EnumDatabaseSchemaDomain.OMNINODE_INTERNAL}
_OMNIINTELLIGENCE_SCHEMA_OWNERS = {"public": "owner_omniintelligence"}
_OMNIINTELLIGENCE_BINDING_PRINCIPALS = {
    "omninode_runtime_service": "role_omniintelligence"
}
# One DSN key across every instance: unlike the application pair, no lane
# rebinds the omniintelligence DSN to a different variable.
_OMNIINTELLIGENCE_BINDING_DSN_ENVS = {
    "omninode_runtime_service": "OMNIINTELLIGENCE_DB_URL"
}

# OMN-15337 (operator ruling R-q, 2026-08-05): the flat forward-migration set
# (POSTGRES_DB=omnibase_infra in docker-compose.infra.yml's forward-migration
# service, knowledge-base:reference/omnibase-infra-per-service-database-url-contract.md's OMNIBASE_INFRA_DB_URL row) is
# omnibase_infra's own runtime database -- distinct from the "application"
# pair and from omniintelligence. delegation_workflow_state
# (docker/migrations/forward/090_create_delegation_workflow_state.sql) is
# ruled OMNINODE_INTERNAL: its tenant_id column is retained as denormalized
# provenance only (never an authorization key), and FORCE-RLS on the
# runtime's own FSM state store would break non-tenant-context access
# (recovery/retries/sweeps). Declared here so the physical database this
# table already lives in has a typed home, the same way OMN-15655 AC-2 gave
# omniintelligence one.
OMNIBASE_INFRA_DATABASE_REF = "omnibase_infra"
OMNIBASE_INFRA_DATABASE_PHYSICAL_NAME = "omnibase_infra"
_OMNIBASE_INFRA_SCHEMAS = {"public": EnumDatabaseSchemaDomain.OMNINODE_INTERNAL}
_OMNIBASE_INFRA_SCHEMA_OWNERS = {"public": "owner_omnibase_infra"}
_OMNIBASE_INFRA_BINDING_PRINCIPALS = {"omninode_runtime_service": "role_omnibase_infra"}
# One DSN key across every instance, per knowledge-base:reference/omnibase-infra-per-service-database-url-contract.md.
_OMNIBASE_INFRA_BINDING_DSN_ENVS = {"omninode_runtime_service": "OMNIBASE_INFRA_DB_URL"}

_EXPECTED_PROFILE_INSTANCE_MAP = {
    "local": "local",
    "test": "local",
    "stability-test": "local",
    "judge": "local",
    "prod": "local",
    # OMN-17150: the collaborator lane's database topology is the same `local`
    # instance every other compose lane resolves. The lane is dev-class and
    # mutable; its DATA is its own (its own Postgres container and its own
    # namespaced volume), but the typed topology it renders is not lane-special.
    "lakshman": "local",
    "dogfood": "local",
    "onex-dev": "onex-dev",
    "onex-prod": "onex-prod",
}
_EXPECTED_PROFILE_INJECTION_SURFACES = {
    "local": ("OmniNode-ai/omnibase_infra", "docker/docker-compose.infra.yml"),
    "test": ("OmniNode-ai/omnibase_infra", "docker/docker-compose.e2e.yml"),
    "stability-test": (
        "OmniNode-ai/omnibase_infra",
        "docker/docker-compose.stability-test.yml",
    ),
    "judge": ("OmniNode-ai/omnibase_infra", "docker/docker-compose.judge.yml"),
    "prod": ("OmniNode-ai/omnibase_infra", "docker/docker-compose.prod.yml"),
    "lakshman": (
        "OmniNode-ai/omnibase_infra",
        "docker/docker-compose.lakshman.yml",
    ),
    "dogfood": (
        "OmniNode-ai/omnibase_infra",
        "docker/docker-compose.dogfood.yml",
    ),
    "onex-dev": (
        "OmniNode-ai/omninode_infra",
        "k8s/onex-dev/runtime/configmap.yaml",
    ),
    "onex-prod": (
        "OmniNode-ai/omninode_infra",
        "k8s/onex-prod/runtime/configmap.yaml",
    ),
}
_EXPECTED_RUNTIME_POLICY_PROFILE_MAP = {
    "dev": "local",
    "stability-test": "stability-test",
    "judge": "judge",
    "prod": "prod",
    # OMN-17150. validate_docker_topology_profile_injections() asserts this map
    # covers the runtime-policy contract's profile set EXACTLY, so a lane added
    # to the contract without a topology profile here fails CI with
    # "runtime-policy profile coverage drift" rather than crashing a live
    # container at boot on an unresolvable ONEX_DATABASE_TOPOLOGY_PROFILE.
    "lakshman": "lakshman",
    "dogfood": "dogfood",
}
SUPPORTED_TOPOLOGY_PROFILES = frozenset(_EXPECTED_PROFILE_INSTANCE_MAP)
TOPOLOGY_PROFILE_INSTANCE_MAP = MappingProxyType(_EXPECTED_PROFILE_INSTANCE_MAP)
# Compatibility name for the draft API. New consumers must use the explicit
# profile terminology because ONEX_ENVIRONMENT is a separate event namespace.
SUPPORTED_ENVIRONMENTS = SUPPORTED_TOPOLOGY_PROFILES

_TOPOLOGY_INSTANCE_ROOT = Path(__file__).resolve().parent / "instances"
_PROFILE_CATALOG_PATH = (
    Path(__file__).resolve().parent / "application_database_profiles.yaml"
)
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_TOPOLOGY_REPOSITORY = "OmniNode-ai/omnibase_infra"
_TOPOLOGY_SOURCE_PREFIX = "src/omnibase_infra/topology/instances"
_PROFILE_CATALOG_SOURCE_PATH = (
    "src/omnibase_infra/topology/application_database_profiles.yaml"
)
_TOPOLOGY_PROFILE_ENV_VAR = "ONEX_DATABASE_TOPOLOGY_PROFILE"
_TOPOLOGY_PROFILE_LINE = re.compile(
    rf"^\s*{_TOPOLOGY_PROFILE_ENV_VAR}:\s*[\"']?(?P<profile>[a-z0-9-]+)"
    r"[\"']?\s*(?:#.*)?$",
    re.MULTILINE,
)

# OMN-17887: no `tenant` schema -- the TENANT domain's schema is `public`.
_EXPECTED_SCHEMAS = {
    "action_authorization_claim": EnumDatabaseSchemaDomain.OMNINODE_INTERNAL,
    "public": EnumDatabaseSchemaDomain.TENANT,
    "omninode_internal": EnumDatabaseSchemaDomain.OMNINODE_INTERNAL,
    "platform_catalog": EnumDatabaseSchemaDomain.PLATFORM_CATALOG,
}
_EXPECTED_SCHEMA_OWNERS = {
    "action_authorization_claim": "owner_omninode_internal",
    "public": "owner_onex_tenant",
    "omninode_internal": "owner_omninode_internal",
    "platform_catalog": "owner_platform_catalog",
}
_EXPECTED_BINDING_PRINCIPALS = {
    "onex_api": "onex_api",
    "tenant_projection": "tenant_projection_writer",
    "app_dashboard": "app_dashboard",
    "omninode_runtime_service": "omninode_runtime",
}
# OMN-15425: `tenant_projection` binds ONEX_TENANT_DB_URL, not
# OMNIDASH_ANALYTICS_DB_URL. The two bindings share the physical database
# (omnidash_analytics) but connect as DIFFERENT principals, and OMN-16911's
# `ProjectionBindingConnections.get()` attests `current_user` against
# `binding.principal` on every connection — so one DSN env cannot serve both
# `app_dashboard` and `tenant_projection_writer`. While it did, the dev lane's
# tenant projections resolved the analytics DSN (role_omnidash on that lane)
# and DLQ'd 100% of their input at the identity attestation. Same separation,
# same reason, as OMNINODE_INTERNAL_DB_URL for `omninode_runtime_service`
# (OMN-16843).
_EXPECTED_BINDING_DSN_ENVS = {
    "local": {
        "onex_api": "OMNINODE_CLOUD_DB_URL",
        "tenant_projection": "ONEX_TENANT_DB_URL",
        "app_dashboard": "OMNIDASH_ANALYTICS_DB_URL",
        "omninode_runtime_service": "OMNINODE_INTERNAL_DB_URL",
    },
    "onex-dev": {
        "onex_api": "OMNINODE_CLOUD_DB_URL",
        "app_dashboard": "DATABASE_URL",
        "omninode_runtime_service": "OMNINODE_INTERNAL_DB_URL",
    },
    "onex-prod": {
        "onex_api": "OMNINODE_CLOUD_DB_URL",
        "app_dashboard": "DATABASE_URL",
        "omninode_runtime_service": "OMNINODE_INTERNAL_DB_URL",
    },
}
# OMN-17556: bindings whose credential is carried by the SECRET STORE, not by a
# process env var. Pinned per instance exactly as the env carriers above are,
# so a silent carrier swap in either direction is drift and fails this check.
#
# Only `tenant_projection` has moved: in OMN-17556 for staging's instance and in
# OMN-28185 for production's, so that both start the same way:
#
#   * It is the binding with no env carrier anywhere on the plane -- no
#     onex-dev manifest ever bound ONEX_TENANT_DB_URL, which is what held the
#     shared runtime in CrashLoopBackOff under ONEX_WIRING_STRICT_MODE
#     (OMN-17519/OMN-17557). Every other binding has a working env carrier
#     today, so moving it here would be a live credential-path change with no
#     incident driving it.
#   * `local` keeps `dsn_env` because the compose lanes materialize it from the
#     host .env, and the compose files are OMN-17562's lane, not this one.
#   * `onex-prod` kept `dsn_env` until OMN-28185. The main runtime opens this
#     binding at start since OMN-20154, so with two carriers a runtime that
#     started on staging could not start on production. A production pin of a
#     runtime with this change needs the key in production's secret store first.
_EXPECTED_BINDING_SECRET_REFS = {
    "local": {},
    "onex-dev": {
        "tenant_projection": "database.tenant_projection.dsn",
    },
    "onex-prod": {"tenant_projection": "database.tenant_projection.dsn"},
}


def _load_profile_catalog(
    profile_catalog_path: Path | None = None,
) -> ModelApplicationDatabaseTopologyProfileCatalog:
    """Load and validate the exact checked-in profile-to-instance contract."""
    path = profile_catalog_path or _PROFILE_CATALOG_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    catalog = ModelApplicationDatabaseTopologyProfileCatalog.model_validate(raw)
    if set(catalog.profiles) != SUPPORTED_TOPOLOGY_PROFILES:
        raise ValueError(
            "Database topology profile set drift: expected "
            f"{sorted(SUPPORTED_TOPOLOGY_PROFILES)}, got "
            f"{sorted(catalog.profiles)}"
        )
    actual_instance_map = {
        profile: binding.instance for profile, binding in catalog.profiles.items()
    }
    if actual_instance_map != _EXPECTED_PROFILE_INSTANCE_MAP:
        raise ValueError(
            "Database topology profile/instance drift: expected "
            f"{_EXPECTED_PROFILE_INSTANCE_MAP}, got {actual_instance_map}"
        )
    actual_surfaces = {
        profile: (binding.deployment_repository, binding.injection_path)
        for profile, binding in catalog.profiles.items()
    }
    if actual_surfaces != _EXPECTED_PROFILE_INJECTION_SURFACES:
        raise ValueError("Database topology profile injection surface drift")
    actual_runtime_profiles = {
        binding.runtime_policy_profile: profile
        for profile, binding in catalog.profiles.items()
        if binding.runtime_policy_profile is not None
    }
    if actual_runtime_profiles != _EXPECTED_RUNTIME_POLICY_PROFILE_MAP:
        raise ValueError("Database topology runtime-policy profile drift")
    return catalog


def _resolve_profile(
    profile: str,
    profile_catalog_path: Path | None = None,
) -> ModelApplicationDatabaseTopologyProfile:
    """Resolve one exact profile without environment inference or fallback."""
    catalog = _load_profile_catalog(profile_catalog_path)
    binding = catalog.profiles.get(profile)
    if binding is None:
        raise ValueError(
            f"Unsupported database topology profile '{profile}'; expected one of "
            f"{sorted(SUPPORTED_TOPOLOGY_PROFILES)}"
        )
    return binding


def _topology_instance_path(
    instance: str,
    topology_root: Path | None = None,
) -> Path:
    """Return one allowlisted checked-in topology instance without fallback."""
    if instance not in _EXPECTED_BINDING_DSN_ENVS:
        raise ValueError(f"Unsupported database topology instance '{instance}'")
    root = topology_root if topology_root is not None else _TOPOLOGY_INSTANCE_ROOT
    path = root / f"{instance}.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            f"Required checked-in deployment topology does not exist: {path}"
        )
    return path


def load_topology_profile(
    profile: str,
    topology_root: Path | None = None,
    *,
    profile_catalog_path: Path | None = None,
) -> ModelDeploymentTopology:
    """Load a topology by its independent database-topology profile."""
    binding = _resolve_profile(profile, profile_catalog_path)
    topology = ModelDeploymentTopology.from_yaml(
        _topology_instance_path(binding.instance, topology_root)
    )
    validate_application_database_invariants(topology, binding.instance)
    validate_omniintelligence_database_invariants(topology)
    validate_omnibase_infra_database_invariants(topology)
    return topology


def load_environment_topology(
    environment: str,
    topology_root: Path | None = None,
    *,
    profile_catalog_path: Path | None = None,
) -> ModelDeploymentTopology:
    """Compatibility wrapper for the explicit database-topology profile API."""
    return load_topology_profile(
        environment,
        topology_root,
        profile_catalog_path=profile_catalog_path,
    )


def validate_application_database_invariants(
    topology: ModelDeploymentTopology,
    topology_instance: str,
) -> None:
    """Fail on physical database, schema, role, or binding drift."""
    if topology_instance not in _EXPECTED_BINDING_DSN_ENVS:
        raise ValueError(
            f"Unsupported database topology instance '{topology_instance}'"
        )

    database = topology.databases.get(APPLICATION_DATABASE_REF)
    if database is None:
        raise ValueError("Topology must declare the 'application' database resource")
    if database.physical_name != APPLICATION_DATABASE_PHYSICAL_NAME:
        raise ValueError(
            "application database must resolve to "
            f"'{APPLICATION_DATABASE_PHYSICAL_NAME}', got '{database.physical_name}'"
        )

    actual_schemas = {name: schema.domain for name, schema in database.schemas.items()}
    if actual_schemas != _EXPECTED_SCHEMAS:
        raise ValueError(
            f"application schema/domain drift: expected {_EXPECTED_SCHEMAS}, "
            f"got {actual_schemas}"
        )
    actual_owners = {name: schema.owner for name, schema in database.schemas.items()}
    if actual_owners != _EXPECTED_SCHEMA_OWNERS:
        raise ValueError(
            f"application schema-owner drift: expected {_EXPECTED_SCHEMA_OWNERS}, "
            f"got {actual_owners}"
        )

    missing_principals = sorted(
        set(_EXPECTED_BINDING_PRINCIPALS.values()) - database.principals.keys()
    )
    if missing_principals:
        raise ValueError(f"application principals missing: {missing_principals}")

    if set(database.bindings) != set(_EXPECTED_BINDING_PRINCIPALS):
        raise ValueError(
            "application binding drift: expected "
            f"{sorted(_EXPECTED_BINDING_PRINCIPALS)}, got "
            f"{sorted(database.bindings)}"
        )
    for binding_name, expected_principal in _EXPECTED_BINDING_PRINCIPALS.items():
        binding = database.bindings[binding_name]
        if binding.database_ref != APPLICATION_DATABASE_REF:
            raise ValueError(
                f"Binding '{binding_name}' must resolve to database_ref "
                f"'{APPLICATION_DATABASE_REF}'"
            )
        if binding.principal != expected_principal:
            raise ValueError(
                f"Binding '{binding_name}' principal drift: expected "
                f"'{expected_principal}', got '{binding.principal}'"
            )
        # OMN-17556: exactly one carrier per binding, pinned per instance. The
        # model already rejects both-set/neither-set at load time; this asserts
        # WHICH carrier this instance is contracted to use, so a binding
        # silently migrating between store and env is drift either way.
        expected_secret_ref = _EXPECTED_BINDING_SECRET_REFS[topology_instance].get(
            binding_name
        )
        expected_dsn_env = _EXPECTED_BINDING_DSN_ENVS[topology_instance].get(
            binding_name
        )
        if expected_secret_ref is not None:
            if binding.secret_ref != expected_secret_ref:
                raise ValueError(
                    f"Binding '{binding_name}' secret_ref drift: expected "
                    f"'{expected_secret_ref}', got '{binding.secret_ref}'"
                )
        elif binding.dsn_env != expected_dsn_env:
            raise ValueError(
                f"Binding '{binding_name}' dsn_env drift: expected "
                f"'{expected_dsn_env}', got '{binding.dsn_env}'"
            )

    bound_principals = {binding.principal for binding in database.bindings.values()}
    if len(bound_principals) != len(database.bindings):
        raise ValueError(
            "Every application-domain pool must resolve to a distinct PostgreSQL "
            "principal"
        )
    if "omninode_runtime" not in topology.services:
        raise ValueError("Topology must declare the omninode_runtime service")
    if "omninode_runtime" in database.bindings:
        raise ValueError(
            "The omninode_runtime service name cannot double as a database binding; "
            "use omninode_runtime_service for the PostgreSQL principal namespace"
        )


def validate_omniintelligence_database_invariants(
    topology: ModelDeploymentTopology,
) -> None:
    """Fail on drift in the omniintelligence service-database declaration.

    ``node_dispatch_outcome_bridge_effect`` runs on the ``effects`` runtime
    profile, where ``ONEX_WIRING_STRICT_MODE`` makes an unresolved
    ``database_ref`` a boot-fatal error rather than a skipped handler. Pinning
    the declaration here means a silent edit to the instance YAML fails the
    topology loader in CI instead of the pod at rollout.
    """
    database = topology.databases.get(OMNIINTELLIGENCE_DATABASE_REF)
    if database is None:
        raise ValueError(
            "Topology must declare the 'omniintelligence' service database; "
            "node contracts declare database_ref: omniintelligence and "
            "strict-mode auto-wiring fails closed without it"
        )
    if database.physical_name != OMNIINTELLIGENCE_DATABASE_PHYSICAL_NAME:
        raise ValueError(
            "omniintelligence database must resolve to "
            f"'{OMNIINTELLIGENCE_DATABASE_PHYSICAL_NAME}', got "
            f"'{database.physical_name}'"
        )

    actual_schemas = {name: schema.domain for name, schema in database.schemas.items()}
    if actual_schemas != _OMNIINTELLIGENCE_SCHEMAS:
        raise ValueError(
            "omniintelligence schema/domain drift: expected "
            f"{_OMNIINTELLIGENCE_SCHEMAS}, got {actual_schemas}"
        )
    actual_owners = {name: schema.owner for name, schema in database.schemas.items()}
    if actual_owners != _OMNIINTELLIGENCE_SCHEMA_OWNERS:
        raise ValueError(
            "omniintelligence schema-owner drift: expected "
            f"{_OMNIINTELLIGENCE_SCHEMA_OWNERS}, got {actual_owners}"
        )

    if set(database.bindings) != set(_OMNIINTELLIGENCE_BINDING_PRINCIPALS):
        raise ValueError(
            "omniintelligence binding drift: expected "
            f"{sorted(_OMNIINTELLIGENCE_BINDING_PRINCIPALS)}, got "
            f"{sorted(database.bindings)}"
        )
    for (
        binding_name,
        expected_principal,
    ) in _OMNIINTELLIGENCE_BINDING_PRINCIPALS.items():
        binding = database.bindings[binding_name]
        if binding.database_ref != OMNIINTELLIGENCE_DATABASE_REF:
            raise ValueError(
                f"Binding '{binding_name}' must resolve to database_ref "
                f"'{OMNIINTELLIGENCE_DATABASE_REF}'"
            )
        if binding.principal != expected_principal:
            raise ValueError(
                f"omniintelligence binding '{binding_name}' principal drift: "
                f"expected '{expected_principal}', got '{binding.principal}'"
            )
        expected_dsn_env = _OMNIINTELLIGENCE_BINDING_DSN_ENVS[binding_name]
        if binding.dsn_env != expected_dsn_env:
            raise ValueError(
                f"omniintelligence binding '{binding_name}' dsn_env drift: "
                f"expected '{expected_dsn_env}', got '{binding.dsn_env}'"
            )


def validate_omnibase_infra_database_invariants(
    topology: ModelDeploymentTopology,
) -> None:
    """Fail on drift in the omnibase_infra runtime-database declaration.

    ``delegation_workflow_state`` (OMN-14208 durable FSM state) is read and
    written through the legacy ``state_io`` contract subcontract, which
    resolves its DSN directly from ``_DB_URL_ENV_MAP`` rather than through a
    ``db_io.db_tables`` binding. Pinning the declaration here means a silent
    edit to the instance YAML fails the topology loader in CI, the same
    protection ``validate_omniintelligence_database_invariants`` gives the
    contract-driven path.
    """
    database = topology.databases.get(OMNIBASE_INFRA_DATABASE_REF)
    if database is None:
        raise ValueError(
            "Topology must declare the 'omnibase_infra' runtime database; "
            "delegation_workflow_state and the flat forward-migration set "
            "live there and OMNIBASE_INFRA_DB_URL resolves against it"
        )
    if database.physical_name != OMNIBASE_INFRA_DATABASE_PHYSICAL_NAME:
        raise ValueError(
            "omnibase_infra database must resolve to "
            f"'{OMNIBASE_INFRA_DATABASE_PHYSICAL_NAME}', got "
            f"'{database.physical_name}'"
        )

    actual_schemas = {name: schema.domain for name, schema in database.schemas.items()}
    if actual_schemas != _OMNIBASE_INFRA_SCHEMAS:
        raise ValueError(
            "omnibase_infra schema/domain drift: expected "
            f"{_OMNIBASE_INFRA_SCHEMAS}, got {actual_schemas}"
        )
    actual_owners = {name: schema.owner for name, schema in database.schemas.items()}
    if actual_owners != _OMNIBASE_INFRA_SCHEMA_OWNERS:
        raise ValueError(
            "omnibase_infra schema-owner drift: expected "
            f"{_OMNIBASE_INFRA_SCHEMA_OWNERS}, got {actual_owners}"
        )

    if set(database.bindings) != set(_OMNIBASE_INFRA_BINDING_PRINCIPALS):
        raise ValueError(
            "omnibase_infra binding drift: expected "
            f"{sorted(_OMNIBASE_INFRA_BINDING_PRINCIPALS)}, got "
            f"{sorted(database.bindings)}"
        )
    for (
        binding_name,
        expected_principal,
    ) in _OMNIBASE_INFRA_BINDING_PRINCIPALS.items():
        binding = database.bindings[binding_name]
        if binding.database_ref != OMNIBASE_INFRA_DATABASE_REF:
            raise ValueError(
                f"Binding '{binding_name}' must resolve to database_ref "
                f"'{OMNIBASE_INFRA_DATABASE_REF}'"
            )
        if binding.principal != expected_principal:
            raise ValueError(
                f"omnibase_infra binding '{binding_name}' principal drift: "
                f"expected '{expected_principal}', got '{binding.principal}'"
            )
        expected_dsn_env = _OMNIBASE_INFRA_BINDING_DSN_ENVS[binding_name]
        if binding.dsn_env != expected_dsn_env:
            raise ValueError(
                f"omnibase_infra binding '{binding_name}' dsn_env drift: "
                f"expected '{expected_dsn_env}', got '{binding.dsn_env}'"
            )


def _drop_undeclared_binding_carriers(dumped: dict[str, object]) -> None:
    """Strip each binding's UNUSED credential-carrier key, in place.

    OMN-17556. The binding model now declares two mutually-exclusive carriers
    (``dsn_env`` / ``secret_ref``) and sets exactly one, so a plain dump gives
    every env-carried binding a ``secret_ref: null`` line. That would be a
    pure-noise diff across every downstream projection -- including the compose
    lanes, which are OMN-17562's files and not this ticket's -- and it would
    advertise a carrier the binding does not have.

    Scoped to the two carrier keys on purpose. A blanket ``exclude_none=True``
    was the obvious move and is WRONG: it also strips ``schema: null`` from
    DATABASE-scoped grants, which the checked-in projections carry and the
    byte-for-byte regeneration test asserts. Measured, not reasoned about --
    that variant failed both projection tests.

    Not lossy: an absent key and an explicit null both mean "not declared", and
    the model rejects a binding declaring NEITHER carrier at load time, so a
    projection can never silently lose the one that was set.
    """
    databases = dumped.get("databases")
    if not isinstance(databases, dict):
        return
    for database in databases.values():
        if not isinstance(database, dict):
            continue
        bindings = database.get("bindings")
        if not isinstance(bindings, dict):
            continue
        for binding in bindings.values():
            if not isinstance(binding, dict):
                continue
            for carrier in ("dsn_env", "secret_ref"):
                if binding.get(carrier) is None:
                    binding.pop(carrier, None)


def render_database_projection(
    environment: str,
    topology_root: Path | None = None,
    *,
    profile_catalog_path: Path | None = None,
) -> dict[str, object]:
    """Render the stable, secret-free database subset for downstream consumers."""
    binding = _resolve_profile(environment, profile_catalog_path)
    source_path = _topology_instance_path(binding.instance, topology_root)
    catalog_path = profile_catalog_path or _PROFILE_CATALOG_PATH
    topology = load_topology_profile(
        environment,
        topology_root,
        profile_catalog_path=profile_catalog_path,
    )
    dumped = topology.model_dump(mode="json")
    _drop_undeclared_binding_carriers(dumped)
    databases = cast("dict[str, object]", dumped["databases"])
    return {
        "schema_version": "1.0",
        "environment": environment,
        "topology_instance": binding.instance,
        "source": {
            "repository": _TOPOLOGY_REPOSITORY,
            "path": f"{_TOPOLOGY_SOURCE_PREFIX}/{binding.instance}.yaml",
            "sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "profile_catalog_path": _PROFILE_CATALOG_SOURCE_PATH,
            "profile_catalog_sha256": hashlib.sha256(
                catalog_path.read_bytes()
            ).hexdigest(),
        },
        "databases": databases,
    }


class ProjectionDumper(yaml.SafeDumper):
    """Dumper that indents sequence items under their parent mapping key.

    PyYAML's default ``SafeDumper`` emits block sequences at the *same*
    indentation as the mapping key that owns them, but every checked-in
    catalog under ``docker/catalog/database-topology/`` is written in the
    indented form. Without this override ``--output`` reformats all seven
    catalogs on every regeneration: measured on ``bf070a94e`` with no
    semantic change at all, a bare re-render produced 819 insertions / 819
    deletions of pure indentation churn. ``validate_database_projection``
    compares parsed YAML, so the drift never failed a gate — it just made
    the documented "regenerate it from the checked-in typed topology"
    instruction unusable, because the real change was buried in style noise
    and collided with every other open PR touching these files.

    ``ModelDeploymentTopology``'s instance writer
    (``scripts/generate_application_database_table_grants.py::_InstanceDumper``)
    already carries the identical override for the same reason; this keeps
    the source instances and their rendered projections on one style
    contract instead of two.
    """

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        return super().increase_indent(flow, False)


def write_database_projection(
    environment: str,
    output: Path,
    topology_root: Path | None = None,
    *,
    profile_catalog_path: Path | None = None,
) -> None:
    """Write a deterministic database projection without secret material."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.dump(
            render_database_projection(
                environment,
                topology_root,
                profile_catalog_path=profile_catalog_path,
            ),
            Dumper=ProjectionDumper,
            sort_keys=True,
            default_flow_style=False,
        ),
        encoding="utf-8",
    )


def validate_database_projection(
    environment: str,
    projection_path: Path,
    topology_root: Path | None = None,
    *,
    profile_catalog_path: Path | None = None,
) -> None:
    """Require a checked-in projection to exactly match its typed source."""
    actual_raw = yaml.safe_load(projection_path.read_text(encoding="utf-8"))
    if not isinstance(actual_raw, dict):
        raise ValueError(f"Database projection must be a mapping: {projection_path}")
    actual = cast("dict[str, object]", actual_raw)
    expected = render_database_projection(
        environment,
        topology_root,
        profile_catalog_path=profile_catalog_path,
    )
    if actual != expected:
        raise ValueError(
            f"Database projection drift for '{environment}': {projection_path}; "
            "regenerate it from the checked-in typed topology"
        )


def _load_docker_consumer_catalog(path: Path) -> ModelDockerDatabaseConsumerCatalog:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ModelDockerDatabaseConsumerCatalog.model_validate(raw)


def validate_docker_topology_profile_injections(
    repo_root: Path = _REPOSITORY_ROOT,
    *,
    profile_catalog_path: Path | None = None,
) -> None:
    """Prove every checked-in Docker lane injects its exact DB profile."""
    catalog = _load_profile_catalog(profile_catalog_path)
    for profile, binding in catalog.profiles.items():
        if binding.deployment_repository != _TOPOLOGY_REPOSITORY:
            continue
        path = repo_root / binding.injection_path
        declared = set(_TOPOLOGY_PROFILE_LINE.findall(path.read_text(encoding="utf-8")))
        if profile not in declared:
            raise ValueError(
                f"Docker topology profile injection drift for '{profile}': "
                f"{binding.injection_path} must declare "
                f"{_TOPOLOGY_PROFILE_ENV_VAR}: {profile}"
            )

    runtime_policy_path = (
        repo_root / "contracts" / "services" / "runtime_policy.contract.yaml"
    )
    runtime_policy = ModelRuntimePolicyContract.model_validate(
        yaml.safe_load(runtime_policy_path.read_text(encoding="utf-8"))
    )
    mapped_runtime_profiles = {
        binding.runtime_policy_profile
        for binding in catalog.profiles.values()
        if binding.runtime_policy_profile is not None
    }
    if mapped_runtime_profiles != set(runtime_policy.profiles):
        raise ValueError("Docker topology runtime-policy profile coverage drift")


def validate_docker_catalog_parity(
    repo_root: Path = _REPOSITORY_ROOT,
    topology_root: Path | None = None,
) -> None:
    """Prove Docker DSN/database bindings consume the local typed topology."""
    environment = "local"
    topology = load_environment_topology(environment, topology_root)
    database = topology.databases[APPLICATION_DATABASE_REF]
    catalog = _load_docker_consumer_catalog(
        repo_root / "docker" / "catalog" / "database-consumers.yaml"
    )
    if catalog.environment != environment:
        raise ValueError(
            f"Docker database catalog targets '{catalog.environment}', expected 'local'"
        )

    services_dir = repo_root / "docker" / "catalog" / "services"
    # OMN-17556: store-carried bindings contribute no env name. `local` has
    # none today, so this is a type-level guard rather than a behavior change --
    # but it must not become `""`, which would match every manifest with an
    # empty required_env entry and silently widen the discovered-consumer set.
    application_dsn_envs = {
        binding.dsn_env
        for binding in database.bindings.values()
        if binding.dsn_env is not None
    }
    discovered_dsn_consumers: set[str] = set()
    for manifest_path in services_dir.glob("*.yaml"):
        manifest = _load_manifest(manifest_path)
        env_names = (
            set(manifest.required_env)
            | manifest.hardcoded_env.keys()
            | manifest.operational_defaults.keys()
            | manifest.catalog_env.keys()
        )
        if env_names & application_dsn_envs:
            discovered_dsn_consumers.add(manifest.name)

    declared_dsn_consumers = {
        service_name
        for service_name, consumer in catalog.consumers.items()
        if consumer.bindings
    } | set(catalog.deferred_consumers)
    if discovered_dsn_consumers != declared_dsn_consumers:
        raise ValueError(
            "Docker application-DSN inventory drift: discovered "
            f"{sorted(discovered_dsn_consumers)}, declared "
            f"{sorted(declared_dsn_consumers)}"
        )

    for service_name, consumer in catalog.consumers.items():
        manifest = _load_manifest(services_dir / f"{service_name}.yaml")
        env_values = {
            **manifest.hardcoded_env,
            **manifest.operational_defaults,
            **manifest.catalog_env,
        }
        env_names = set(manifest.required_env) | env_values.keys()
        for binding_name in consumer.bindings:
            binding = database.bindings.get(binding_name)
            if binding is None:
                raise ValueError(
                    f"Docker service '{service_name}' references unknown topology "
                    f"binding '{binding_name}'"
                )
            if binding.dsn_env is None:
                raise ValueError(
                    f"Docker service '{service_name}' references binding "
                    f"'{binding_name}', which is store-carried (secret_ref "
                    f"{binding.secret_ref!r}) on this instance and therefore "
                    "has no env var for a compose service to consume"
                )
            if binding.dsn_env not in env_names:
                raise ValueError(
                    f"Docker service '{service_name}' must consume "
                    f"{binding.dsn_env} for binding '{binding_name}'"
                )
        for env_name in consumer.physical_database_envs:
            if env_values.get(env_name) != database.physical_name:
                raise ValueError(
                    f"Docker service '{service_name}' {env_name} must be "
                    f"'{database.physical_name}', got {env_values.get(env_name)!r}"
                )


__all__ = [
    "APPLICATION_DATABASE_REF",
    "OMNIBASE_INFRA_DATABASE_REF",
    "OMNIINTELLIGENCE_DATABASE_REF",
    "SUPPORTED_ENVIRONMENTS",
    "SUPPORTED_TOPOLOGY_PROFILES",
    "TOPOLOGY_PROFILE_INSTANCE_MAP",
    "load_environment_topology",
    "load_topology_profile",
    "render_database_projection",
    "validate_application_database_invariants",
    "validate_database_projection",
    "validate_docker_catalog_parity",
    "validate_docker_topology_profile_injections",
    "validate_omnibase_infra_database_invariants",
    "validate_omniintelligence_database_invariants",
    "write_database_projection",
]
