# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Provisioning proofs for the tenant_projection_writer identity (OMN-15425).

Enforcement shipped ahead of provisioning here, which is why these tests are
written the way they are. ``application_database.py`` has required
``tenant_projection -> tenant_projection_writer`` for the tenant projection
binding since OMN-15421, and OMN-16911's ``ProjectionBindingConnections.get()``
attests ``(current_user, current_database())`` against that declaration on every
connection — but nothing ever created the role. On the .201 dev lane
(2026-08-29) that produced 143/143 DLQ'd messages on
``node_projection_delegation_inference_response`` with

    PermissionError: Projection binding 'tenant_projection' connected as
      ('role_omnidash', 'omnidash_analytics'),
      expected ('tenant_projection_writer', 'omnidash_analytics')

Two halves close it and both are pinned here:

* ``103_create_tenant_projection_writer_role.sql`` — the cluster-wide role, with
  the RLS-relevant attributes off, no credential material, and no ``\\connect``
  (a new cross-database flat migration is a hard reject, OMN-15819).
* ``nodes/node_projection_delegation_inference_response/0004_grant_tenant_projection_writer.sql``
  — the schema/table authorization, delivered through the node-owned loop, which
  is the only sanctioned path that connects to ``omnidash_analytics``.

The text checks pin the security-critical properties so a later edit cannot
weaken them silently. The live-apply proofs then drive every claim through a
real throwaway cluster and a real client connection, because a role's behaviour
is not a property of the migration's prose.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import psycopg2
import pytest
import yaml

from tests.helpers.util_migration_shape import without_guarded_column_additions
from tests.integration.migrations.conftest import EphemeralPostgres

REPO_ROOT = Path(__file__).parent.parent.parent.parent
MIGRATION_FILE = (
    REPO_ROOT
    / "docker"
    / "migrations"
    / "forward"
    / "103_create_tenant_projection_writer_role.sql"
)
ROLLBACK_FILE = (
    REPO_ROOT
    / "docker"
    / "migrations"
    / "rollback"
    / "rollback_103_create_tenant_projection_writer_role.sql"
)
GRANT_FILE = (
    REPO_ROOT
    / "docker"
    / "migrations"
    / "forward"
    / "nodes"
    / "node_projection_delegation_inference_response"
    / "0004_grant_tenant_projection_writer.sql"
)
EARLY_REASSERT_GRANT_FILE = (
    REPO_ROOT
    / "docker"
    / "migrations"
    / "forward"
    / "nodes"
    / "node_projection_delegation_inference_response"
    / "0005_reassert_tenant_projection_writer_projection_grants.sql"
)
WRITER_GRANT_FILES = {
    "agent_routing_decisions": (
        REPO_ROOT
        / "docker"
        / "migrations"
        / "forward"
        / "nodes"
        / "node_projection_routing_decision"
        / "0023_grant_tenant_projection_writer_agent_routing_decisions.sql"
    ),
    "dep_health_findings": (
        REPO_ROOT
        / "docker"
        / "migrations"
        / "forward"
        / "nodes"
        / "node_projection_dep_health"
        / "004_grant_tenant_projection_writer_dep_health_findings.sql"
    ),
    "pattern_learning_artifacts": (
        REPO_ROOT
        / "docker"
        / "migrations"
        / "forward"
        / "nodes"
        / "node_projection_pattern_learning"
        / "002_grant_tenant_projection_writer_pattern_learning_artifacts.sql"
    ),
    "savings_estimates": (
        REPO_ROOT
        / "docker"
        / "migrations"
        / "forward"
        / "nodes"
        / "node_projection_savings"
        / "090_grant_tenant_projection_writer_savings_estimates.sql"
    ),
    "tenant_inference_credentials": (
        REPO_ROOT
        / "docker"
        / "migrations"
        / "forward"
        / "nodes"
        / "node_projection_tenant_credentials"
        / "003_grant_tenant_projection_writer_tenant_inference_credentials.sql"
    ),
    "tenant_computer_providers": (
        REPO_ROOT
        / "docker"
        / "migrations"
        / "forward"
        / "nodes"
        / "node_projection_tenant_credentials"
        / "005_grant_tenant_projection_writer_tenant_computer_providers.sql"
    ),
}
# OMN-19977: 0004 is an applied transcription that predates every relation a
# vendored node migration adds later (metering_summary, usage_by_model_day). Such
# a relation carries its tenant_projection_writer grant in its own node lineage,
# in the grant migration vendored byte-identical from omnimarket, so the writer
# grant set is read from every forward node migration, not from 0004 alone.
FORWARD_NODES_ROOT = REPO_ROOT / "docker" / "migrations" / "forward" / "nodes"
AGGREGATE_VIEWS_FILE = (
    REPO_ROOT
    / "docker"
    / "migrations"
    / "forward"
    / "nodes"
    / "node_projection_delegation"
    / "0039_delegation_aggregate_views_per_tenant.sql"
)
SAVINGS_AGGREGATE_VIEWS_FILE = (
    REPO_ROOT
    / "docker"
    / "migrations"
    / "forward"
    / "nodes"
    / "node_projection_savings"
    / "089_savings_aggregate_views_per_tenant.sql"
)
# OMN-21970: the per-day view's SELECT is carried by the migration that creates
# it, for the same reason 0039's and 089's are.
DAILY_VIEW_FILE = (
    REPO_ROOT
    / "docker"
    / "migrations"
    / "forward"
    / "nodes"
    / "node_projection_delegation"
    / "0067_delegation_daily_view.sql"
)

# OMN-26623: the weekly delegation-quality view's SELECT is carried by the migration
# that creates it, for the same reason 0067's is.
WEEKLY_QUALITY_VIEW_FILE = (
    REPO_ROOT
    / "docker"
    / "migrations"
    / "forward"
    / "nodes"
    / "node_projection_delegation"
    / "0070_delegation_quality_weekly_view.sql"
)
AGENT_MESSAGE_BOARD_GRANT_FILE = (
    REPO_ROOT
    / "docker"
    / "migrations"
    / "forward"
    / "nodes"
    / "node_projection_agent_message"
    / "0001_grant_tenant_projection_writer_agent_messages.sql"
)
BOOTSTRAP_SCRIPT = (
    REPO_ROOT / "docker" / "migrations" / "forward" / "000_create_multiple_databases.sh"
)
LOCAL_TOPOLOGY = (
    REPO_ROOT / "src" / "omnibase_infra" / "topology" / "instances" / "local.yaml"
)
RUNNER = REPO_ROOT / "scripts" / "run-forward-migrations.sh"
CLUSTER_SEED = REPO_ROOT / "docker" / "legacy-rds-fixture" / "cluster-seed.sql"
LEGACY_SEED = REPO_ROOT / "docker" / "legacy-rds-fixture" / "legacy-seed.sql"

PRINCIPAL = "tenant_projection_writer"


def _executable_lines(path: Path) -> list[str]:
    """Drop SQL comment lines so a rationale cannot satisfy a code assertion."""
    return [
        line
        for line in path.read_text().splitlines()
        if not line.lstrip().startswith("--")
    ]


_WRITER_GRANT_STATEMENT = re.compile(
    r"GRANT SELECT, INSERT, UPDATE ON "
    r"((?:public\.)?[a-z0-9_]+(?:, (?:public\.)?[a-z0-9_]+)*) "
    rf"TO {PRINCIPAL}\b"
)


def _writer_grants_in(path: Path) -> set[str]:
    """Relations one migration grants SELECT, INSERT, UPDATE to the writer.

    Whitespace is collapsed first, so a statement split over several lines
    (the usage_by_model_day grant names two relations in one GRANT) reads the
    same as the one-line form 0004 uses inside its DO block.
    """
    text = " ".join(" ".join(_executable_lines(path)).split())
    return {
        name.strip().removeprefix("public.")
        for match in _WRITER_GRANT_STATEMENT.finditer(text)
        for name in match.group(1).split(",")
    }


def _executable_text(path: Path) -> str:
    return "\n".join(_executable_lines(path))


# =============================================================================
# 102 — the role migration's text contract
# =============================================================================


@pytest.mark.integration
def test_102_creates_the_role_with_every_bypass_flag_off() -> None:
    sql = MIGRATION_FILE.read_text()

    assert f"CREATE ROLE {PRINCIPAL} WITH" in sql
    for attribute in (
        "NOLOGIN",
        "NOSUPERUSER",
        "NOBYPASSRLS",
        "NOCREATEDB",
        "NOCREATEROLE",
        "NOREPLICATION",
    ):
        assert attribute in sql, f"{attribute} must be pinned at create time"


@pytest.mark.integration
def test_102_enforces_the_escalation_negations_on_a_preexisting_role() -> None:
    """Presence of the role is not the property — the flags are.

    rolsuper or rolbypassrls on this principal exempts every tenant projection
    write from the OMN-14894 tenant_isolation policies, which turns the whole P5
    isolation proof into a false clean rather than evidence.
    """
    sql = MIGRATION_FILE.read_text()

    assert f"ALTER ROLE {PRINCIPAL} NOSUPERUSER NOBYPASSRLS NOREPLICATION" in sql


@pytest.mark.integration
def test_102_never_revokes_the_deployment_owned_login_attach() -> None:
    """NOLOGIN is create-time only (094's invariant, OMN-15343).

    The LOGIN + password attach is deployment-owned — minted by
    000_create_multiple_databases.sh's LOGIN_ONLY_ROLE_MAP on compose lanes and
    by the secret store on managed ones. Re-asserting NOLOGIN would revoke that
    attach as a side effect of recording a migration.
    """
    for statement in re.findall(
        rf"ALTER ROLE {PRINCIPAL}[^';]*", _executable_text(MIGRATION_FILE)
    ):
        assert "NOLOGIN" not in statement, (
            "NOLOGIN belongs to CREATE ROLE only; re-asserting it on a "
            f"pre-existing role revokes a deployment-owned attach: {statement!r}"
        )


@pytest.mark.integration
def test_102_gates_every_privileged_statement_on_an_observed_divergence() -> None:
    """No unconditional ALTER ROLE may survive.

    An unconditional ALTER is not idempotent, it is a privilege demand made on
    every apply — which is what made 094 undeliverable under the ordinary
    non-CREATEROLE service role the managed lane's migration Job runs as
    (OMN-15343). Every ALTER must sit inside a DO block that read pg_roles first.
    """
    in_do_block = False
    for line in _executable_lines(MIGRATION_FILE):
        stripped = line.strip()
        if stripped.upper().startswith("DO $$"):
            in_do_block = True
        if stripped == "$$;":
            in_do_block = False
            continue
        assert in_do_block or not stripped.startswith("ALTER ROLE"), (
            "top-level (ungated) ALTER ROLE found; it must be inside a DO block "
            f"gated on a pg_roles read: {stripped!r}"
        )


@pytest.mark.integration
def test_102_contains_no_credential_material() -> None:
    sql = MIGRATION_FILE.read_text().upper()

    assert "PASSWORD '" not in sql and "ENCRYPTED PASSWORD" not in sql, (
        "credential material must never live in a migration; the LOGIN + "
        "password attach is a deployment-owned step, referenced by variable name"
    )


@pytest.mark.integration
def test_102_carries_no_foreign_connect_and_no_schema_or_table_grant() -> None:
    """The flat corpus's one-database rule (OMN-15819) is structural here.

    A NEW flat migration whose ``\\connect`` names a database other than
    ``omnibase_infra`` is a hard reject: the k8s Job that applies this corpus
    gates its ``psql -f`` loop on ``directive_db == "$DB_NAME"`` and can never
    deliver such a file. The schema/table half therefore rides the node-owned
    loop, and this file stays valid in any database context.
    """
    executable = _executable_text(MIGRATION_FILE)

    assert "\\connect" not in executable
    assert "GRANT USAGE ON SCHEMA" not in executable.upper()
    assert "ALTER DEFAULT PRIVILEGES" not in executable.upper()
    assert "GRANT CONNECT ON DATABASE omnidash_analytics" in executable, (
        "the topology declares DATABASE/CONNECT for this principal, and that "
        "grant is cluster-wide so it needs no \\connect"
    )


@pytest.mark.integration
def test_102_reads_back_the_connect_grant_instead_of_trusting_it() -> None:
    """A privilege-less GRANT warns and returns success — it does not raise.

    Proven in the OMN-15425 scratch replay (postgres:16-alpine, ordinary
    NOCREATEROLE login role): 102 completed with exit 0 and
    ``WARNING: no privileges were granted for "omnidash_analytics"``. Without the
    read-back the file would record itself as applied on a lane where the
    principal cannot connect at all — the same silent-success class OMN-15819
    unmasked for the ledger.
    """
    executable = _executable_text(MIGRATION_FILE)

    assert (
        f"has_database_privilege('{PRINCIPAL}', 'omnidash_analytics', 'CONNECT')"
        in executable
    )


@pytest.mark.integration
def test_102_rollback_revokes_before_dropping() -> None:
    sql = ROLLBACK_FILE.read_text()

    assert f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {PRINCIPAL}" in sql
    assert f"REVOKE CONNECT ON DATABASE omnidash_analytics FROM {PRINCIPAL}" in sql
    assert f"DROP ROLE IF EXISTS {PRINCIPAL}" in sql


# =============================================================================
# The provisioning seam — credential by reference, never by value
# =============================================================================


@pytest.mark.integration
def test_login_credential_is_minted_by_reference_at_the_bootstrap_seam() -> None:
    """OMN-16843's LOGIN_ONLY_ROLE_MAP, not SERVICE_DB_MAP.

    SERVICE_DB_MAP's path issues ``GRANT USAGE, CREATE ON SCHEMA public`` plus
    blanket default privileges. CREATE on the schema lets the role OWN tables,
    and Postgres exempts a table's owner from RLS unconditionally — FORCE
    included. For this principal specifically that would silently undo the
    isolation the whole P5 cut exists to establish.
    """
    script = BOOTSTRAP_SCRIPT.read_text()
    login_only_block = script.split("LOGIN_ONLY_ROLE_MAP=(", 1)[1].split(")", 1)[0]

    assert f'"{PRINCIPAL}:TENANT_PROJECTION_WRITER_PASSWORD"' in login_only_block
    assert f"{PRINCIPAL}:" not in script.split("LOGIN_ONLY_ROLE_MAP", 1)[0], (
        "the principal must not also appear in SERVICE_DB_MAP"
    )


@pytest.mark.integration
def test_tenant_projection_binds_its_own_dsn_env_not_the_analytics_one() -> None:
    """One binding, one login role, one DSN env.

    ``app_dashboard`` and ``tenant_projection`` share the physical database but
    connect as different principals, and OMN-16911 attests ``current_user`` per
    binding — so a single DSN env cannot satisfy both. While it did, the dev
    lane's tenant projections resolved the analytics DSN (``role_omnidash`` on
    that lane) and DLQ'd 100% of their input at the attestation.
    """
    topology = yaml.safe_load(LOCAL_TOPOLOGY.read_text())
    bindings = topology["databases"]["application"]["bindings"]

    tenant_binding = bindings["tenant_projection"]
    assert tenant_binding["principal"] == PRINCIPAL
    assert tenant_binding["dsn_env"] == "ONEX_TENANT_DB_URL"

    dsn_envs = [binding["dsn_env"] for binding in bindings.values()]
    assert dsn_envs.count("ONEX_TENANT_DB_URL") == 1, (
        "the tenant projection DSN env must be exclusive to its own binding"
    )


# =============================================================================
# 0004 — the grant migration's text contract
# =============================================================================


def _declared_table_objects(privilege: str) -> set[str]:
    """Topology TABLE objects whose declared privileges include ``privilege``.

    A TABLE grant block is not automatically a WRITE block. ``access: read`` in
    a node contract's ``db_io.db_tables`` maps to ``READ_PRIVILEGES`` --
    ``{SELECT}`` -- in ``topology/table_grant_derivation.py``, and the generator
    emits it as its own TABLE block with ``privileges: [SELECT]``. Unioning
    every TABLE block's objects and comparing that to a write-triple grant
    therefore asks a read declaration to satisfy a write assertion, which it
    can never do.
    """
    topology = yaml.safe_load(LOCAL_TOPOLOGY.read_text())
    principal = topology["databases"]["application"]["principals"][PRINCIPAL]
    return {
        name
        for grant in principal["grants"]
        if grant["object_type"] == "TABLE" and privilege in grant["privileges"]
        for name in grant["objects"]
    }


@pytest.mark.integration
def test_grant_migration_matches_the_topology_declared_writable_table_set() -> None:
    """The grant list is a transcription of the topology, not a hand-picked set.

    The topology's TABLE grants are themselves generated from node contract
    ``db_io.db_tables`` declarations by
    ``scripts/generate_application_database_table_grants.py --write``. If a
    contract adds a tenant-classified relation it WRITES and this file is not
    updated in the same change, the new table's writes are denied at runtime —
    this test is what turns that into a red build instead of a silent zero-row
    projection.

    Scoped to the WRITABLE declarations (OMN-18159). The read-only half is not
    dropped: it is asserted immediately below, against the file that actually
    carries it, plus a refusal that it is never handed write privileges.
    """
    declared = _declared_table_objects("INSERT")

    transcribed = _writer_grants_in(GRANT_FILE)
    granted: set[str] = set().union(
        *(
            _writer_grants_in(path)
            for path in sorted(FORWARD_NODES_ROOT.glob("*/*.sql"))
        )
    )

    assert transcribed, "positive control: 0004 transcribes writer grants"
    assert transcribed <= granted
    assert declared, "positive control: the topology declares writable tables"
    assert granted == declared, (
        "grant migration drifted from the topology declaration: "
        f"missing={sorted(declared - granted)!r} extra={sorted(granted - declared)!r}"
    )


@pytest.mark.integration
def test_read_only_declarations_are_granted_select_and_never_write() -> None:
    """A read declaration is delivered as SELECT, and only as SELECT.

    The four delegation aggregates are SQL VIEWS over ``delegation_events``
    (``node_projection_delegation`` migrations 0039/0040). They are declared
    ``access: read`` and the generator emits them as a ``privileges: [SELECT]``
    TABLE block. Their grant is carried by the migration that CREATES them,
    not by :data:`GRANT_FILE`, because a grant belongs with the relation it
    names -- 0039 has to DROP and CREATE each view, and a DROP discards the
    view's privileges along with it, so restoring them anywhere else would
    leave a window where the relation exists and nothing can read it.

    OMN-17426 added a fifth read-only relation, ``projection_cost_savings_
    overview`` -- a ``node_projection_savings`` view, not a
    ``node_projection_delegation`` one, so its grant is carried by that node's
    own creating migration (089), not by 0039. The two source files are
    unioned here for the same reason :data:`GRANT_FILE` alone was never
    enough: the grant belongs with the relation it names, and different
    relations here are named by different nodes' migrations.

    Both halves are asserted. Missing the SELECT would deny the reader at
    runtime, which is the same silent-zero-rows shape the writable test above
    exists to prevent. Carrying a write would be worse than redundant: 0040
    made these views ``security_invoker`` precisely so a read evaluates
    row-level security against the CALLER, and INSERT/UPDATE on a grouped
    aggregate view is not a coherent privilege to hold.
    """
    read_only = _declared_table_objects("SELECT") - _declared_table_objects("INSERT")
    assert read_only, "positive control: the topology declares read-only relations"

    aggregate_views_sql = (
        AGGREGATE_VIEWS_FILE.read_text()
        + SAVINGS_AGGREGATE_VIEWS_FILE.read_text()
        + DAILY_VIEW_FILE.read_text()
        + WEEKLY_QUALITY_VIEW_FILE.read_text()
        + AGENT_MESSAGE_BOARD_GRANT_FILE.read_text()
    )
    select_granted = set(
        re.findall(
            rf"GRANT SELECT ON (?:public\.)?([a-z0-9_]+) TO {PRINCIPAL}",
            aggregate_views_sql,
        )
    )
    assert read_only <= select_granted, (
        "read-only topology declarations are not granted SELECT: "
        f"missing={sorted(read_only - select_granted)!r}"
    )

    write_granted = set(
        re.findall(
            r"GRANT [A-Z, ]*(?:INSERT|UPDATE|DELETE)[A-Z, ]* ON "
            rf"(?:public\.)?([a-z0-9_]+) TO {PRINCIPAL}",
            GRANT_FILE.read_text() + aggregate_views_sql,
        )
    )
    assert not (read_only & write_granted), (
        "a read-only declaration was granted write privileges: "
        f"{sorted(read_only & write_granted)!r}"
    )


@pytest.mark.integration
def test_grant_migration_never_grants_delete_or_default_privileges() -> None:
    """A projection writer upserts; it does not reshape the table.

    And ``ALTER DEFAULT PRIVILEGES IN SCHEMA public`` is specifically forbidden:
    ``public`` still physically hosts ~40 OMNINODE_INTERNAL-domain families
    pending their own cutovers, so a default-privileges grant there would hand
    this principal access to every future internal-domain table as it appears —
    violating this ticket's own "cannot access internal relations" criterion.
    """
    executable = _executable_text(GRANT_FILE).upper()

    assert "DELETE" not in executable
    assert "ALTER DEFAULT PRIVILEGES" not in executable
    assert "GRANT SELECT, INSERT, UPDATE ON PUBLIC." in executable


@pytest.mark.integration
def test_grant_migration_proves_the_role_exists_before_granting() -> None:
    sql = GRANT_FILE.read_text()

    assert f"'{PRINCIPAL}'::regrole" in sql
    assert f"CREATE ROLE {PRINCIPAL} WITH" in sql


@pytest.mark.integration
def test_writer_grants_follow_their_relation_owner_lineages() -> None:
    """Each SIU grant follows its creating migration in lexical runner order.

    The topology maps these tenant-domain relations to their current physical
    ``public`` schema. The carrier needs the three additional contracts it owns;
    savings upserts ``savings_estimates`` and credentials inserts/updates
    ``tenant_inference_credentials``. None of their handlers deletes. The
    routing-overlay write is already in 0004, so this repair must not widen it
    or grant a schema/default privilege.
    """
    assert not EARLY_REASSERT_GRANT_FILE.exists(), (
        "cross-lineage 0005 runs before every carrier relation on a fresh "
        "database; grants must live after their owning table migrations"
    )

    for relation, grant_file in WRITER_GRANT_FILES.items():
        assert grant_file.is_file(), f"missing owner-lineage grant for {relation}"
        executable = _executable_text(grant_file).upper()
        expected = f"PUBLIC.{relation.upper()}"
        granted = set(
            re.findall(
                r"GRANT SELECT, INSERT, UPDATE ON (PUBLIC\.[A-Z0-9_]+) "
                rf"TO {PRINCIPAL.upper()}",
                executable,
            )
        )
        assert granted == {expected}
        assert f"TO_REGCLASS('{expected}')" in executable
        assert "RAISE EXCEPTION" in executable
        assert "DELETE" not in executable
        assert "ALL TABLES" not in executable
        assert "DEFAULT PRIVILEGES" not in executable
        assert "1 / COUNT" not in executable
        for privilege in ("SELECT", "INSERT", "UPDATE"):
            assert (
                f"HAS_TABLE_PRIVILEGE('{PRINCIPAL.upper()}', '{expected}', "
                f"'{privilege}')"
            ) in executable


@pytest.mark.integration
@pytest.mark.postgres
def test_owner_lineage_grant_migration_fails_when_a_grant_is_mutated_away(
    ephemeral_postgres: EphemeralPostgres, tmp_path: Path
) -> None:
    """The postcondition must reject a partial SIU grant, not merely return rows."""
    with ephemeral_postgres.connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute(f"CREATE ROLE {PRINCIPAL}")
            cursor.execute("CREATE TABLE public.agent_routing_decisions (id bigint)")

    mutated = tmp_path / "0023_mutated_partial_grant.sql"
    mutated.write_text(
        WRITER_GRANT_FILES["agent_routing_decisions"]
        .read_text()
        .replace(
            "GRANT SELECT, INSERT, UPDATE ON public.agent_routing_decisions",
            "GRANT SELECT ON public.agent_routing_decisions",
            1,
        )
    )

    result = ephemeral_postgres.psql("-v", "ON_ERROR_STOP=1", "-f", str(mutated))

    assert result.returncode != 0
    assert "missing required tenant_projection_writer privilege" in result.stderr


def _seed_fixture_cluster(pg: EphemeralPostgres, *, legacy: bool) -> None:
    """Reuse the CI fixture's exact fresh or legacy database preparation."""
    for seed in (CLUSTER_SEED, *((LEGACY_SEED,) if legacy else ())):
        result = pg.psql("-v", "ON_ERROR_STOP=1", "-f", str(seed))
        assert result.returncode == 0, result.stderr


#: Wall-clock budget for one full pass of the forward migration set.
#:
#: 180s was tuned against the native backend, where the cluster answers on a
#: unix socket in the same kernel. It is not a property of the migrations: the
#: container backend publishes TCP on loopback instead, and the runner pays that
#: extra round trip once per psql invocation across the whole forward set, which
#: overruns 180s on an otherwise healthy host. A budget that encodes one
#: transport's cost silently reclassifies a slower transport as a failure, so
#: the number is named here, allowed to differ per backend, and overridable for
#: a host slower than both.
_FORWARD_RUNNER_TIMEOUT_ENV = "ONEX_FORWARD_RUNNER_TIMEOUT_SECONDS"
_FORWARD_RUNNER_TIMEOUT_NATIVE = 180
_FORWARD_RUNNER_TIMEOUT_TCP = 600


def _forward_runner_timeout(pg: EphemeralPostgres) -> int:
    override = os.environ.get(_FORWARD_RUNNER_TIMEOUT_ENV, "")
    if override:
        return int(override)
    # The native backend passes a socket DIRECTORY as the host; the container
    # backend passes a loopback address. That distinction is exactly the cost
    # difference the budget has to absorb.
    return (
        _FORWARD_RUNNER_TIMEOUT_NATIVE
        if Path(pg.socket_dir).is_dir()
        else _FORWARD_RUNNER_TIMEOUT_TCP
    )


def _run_forward_migrations(pg: EphemeralPostgres) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["sh", str(RUNNER)],
        env={
            **os.environ,
            "POSTGRES_HOST": pg.socket_dir,
            "POSTGRES_PORT": str(pg.port),
            "POSTGRES_USER": "postgres",
            "POSTGRES_PASSWORD": "",
            "POSTGRES_DB": "omnibase_infra",
            "NODE_POSTGRES_DB": "omnidash_analytics",
            "MIGRATIONS_DIR": str(REPO_ROOT / "docker" / "migrations" / "forward"),
            "PG_WAIT_RETRIES": "2",
        },
        capture_output=True,
        text=True,
        timeout=_forward_runner_timeout(pg),
        check=False,
    )


@pytest.mark.integration
@pytest.mark.ephemeral_pg
@pytest.mark.parametrize("legacy", [False, True], ids=("fresh", "legacy"))
def test_owner_lineage_grants_complete_the_real_forward_runner(
    ephemeral_postgres: EphemeralPostgres, legacy: bool
) -> None:
    """The CI fresh/legacy seeds reach owner-lineage SIU grants in one run."""
    _seed_fixture_cluster(ephemeral_postgres, legacy=legacy)

    result = _run_forward_migrations(ephemeral_postgres)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Sentinel set. Migration gate will report HEALTHY." in result.stdout
    for relation, grant_file in WRITER_GRANT_FILES.items():
        migration_id = f"node:{grant_file.parent.name}:{grant_file.name}"
        assert migration_id in result.stdout
        privileges = ephemeral_postgres.psql(
            "-tAc",
            "SELECT has_table_privilege("
            f"'{PRINCIPAL}', 'public.{relation}', 'SELECT')::text || ',' || "
            "has_table_privilege("
            f"'{PRINCIPAL}', 'public.{relation}', 'INSERT')::text || ',' || "
            "has_table_privilege("
            f"'{PRINCIPAL}', 'public.{relation}', 'UPDATE')::text",
            dbname="omnidash_analytics",
        )
        assert privileges.returncode == 0, privileges.stderr
        assert privileges.stdout.strip() == "true,true,true"


# =============================================================================
# Live-apply proofs
#
# Everything above pins text. None of it applies a migration or opens a
# connection, so none of it can prove the role behaves the way the prose claims.
# These do.
# =============================================================================


def _apply_102(pg: EphemeralPostgres, *, user: str = "postgres") -> None:
    result = pg.psql("-v", "ON_ERROR_STOP=1", "-f", str(MIGRATION_FILE), user=user)
    assert result.returncode == 0, result.stderr


@pytest.mark.integration
@pytest.mark.postgres
def test_102_applies_idempotently_with_the_flags_off(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _apply_102(ephemeral_postgres)
    _apply_102(ephemeral_postgres)

    conn = ephemeral_postgres.connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT rolcanlogin, rolsuper, rolbypassrls, rolcreatedb, "
                "rolcreaterole, rolreplication FROM pg_roles WHERE rolname = %s",
                (PRINCIPAL,),
            )
            row = cur.fetchone()
    finally:
        conn.close()

    assert row is not None, "the role must exist after the migration applies"
    assert row == (False, False, False, False, False, False)


@pytest.mark.integration
@pytest.mark.postgres
def test_102_corrects_an_observed_escalation(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    """A pre-existing escalated role is corrected, never trusted."""
    _apply_102(ephemeral_postgres)

    conn = ephemeral_postgres.connect()
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(f"ALTER ROLE {PRINCIPAL} BYPASSRLS CREATEDB CREATEROLE")
    finally:
        conn.close()

    _apply_102(ephemeral_postgres)

    conn = ephemeral_postgres.connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT rolbypassrls, rolcreatedb, rolcreaterole FROM pg_roles "
                "WHERE rolname = %s",
                (PRINCIPAL,),
            )
            row = cur.fetchone()
    finally:
        conn.close()

    assert row == (False, False, False)


@pytest.mark.integration
@pytest.mark.postgres
def test_102_applies_cleanly_under_an_ordinary_non_createrole_role(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    """The live managed-lane case (OMN-15343).

    The k8s migration Job holds no cluster-admin credential by design, and the
    managed instance has no ``postgres`` role at all. A migration that cannot be
    recorded there blocks every migration behind it, so this file has to be a
    true no-op once the role is already in its required state.
    """
    _apply_102(ephemeral_postgres)

    conn = ephemeral_postgres.connect()
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE ROLE plain_service_role WITH LOGIN NOSUPERUSER NOCREATEDB "
                "NOCREATEROLE NOBYPASSRLS NOREPLICATION"
            )
    finally:
        conn.close()

    _apply_102(ephemeral_postgres, user="plain_service_role")


@pytest.mark.integration
@pytest.mark.postgres
def test_the_provisioned_role_is_denied_internal_and_catalog_schemas(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    """AC: tenant projection writes cannot reach internal relations.

    102 grants CONNECT and nothing else, and 0004 grants USAGE on ``public`` and
    ``tenant`` only. No path in either file widens that, so the internal and
    catalog schemas are refused at the schema boundary — before any table ACL or
    RLS policy is consulted.
    """
    _apply_102(ephemeral_postgres)

    admin = ephemeral_postgres.connect()
    admin.autocommit = True
    try:
        with admin.cursor() as cur:
            cur.execute(
                f"ALTER ROLE {PRINCIPAL} WITH LOGIN PASSWORD 'ephemeral-proof-only'"  # pragma: allowlist secret
            )
            cur.execute("CREATE SCHEMA omninode_internal")
            cur.execute("CREATE TABLE omninode_internal.live_events (id int)")
    finally:
        admin.close()

    writer = ephemeral_postgres.connect(user=PRINCIPAL)
    try:
        with writer.cursor() as cur:
            with pytest.raises(psycopg2.errors.InsufficientPrivilege):
                cur.execute("SELECT count(*) FROM omninode_internal.live_events")
    finally:
        writer.close()


@pytest.mark.integration
@pytest.mark.postgres
def test_the_provisioned_role_reads_back_the_attested_identity_tuple(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    """The exact comparison ``ProjectionBindingConnections.get()`` performs.

    It executes ``SELECT current_user, current_database()`` and refuses unless
    the tuple equals ``(binding.principal, binding.physical_database)``. This
    proves the provisioned identity satisfies that check on the principal half —
    the half that was ``role_omnidash`` on the dev lane and produced 143/143 DLQ.
    """
    _apply_102(ephemeral_postgres)

    admin = ephemeral_postgres.connect()
    admin.autocommit = True
    try:
        with admin.cursor() as cur:
            cur.execute(
                f"ALTER ROLE {PRINCIPAL} WITH LOGIN PASSWORD 'ephemeral-proof-only'"  # pragma: allowlist secret
            )
    finally:
        admin.close()

    writer = ephemeral_postgres.connect(user=PRINCIPAL)
    try:
        with writer.cursor() as cur:
            cur.execute("SELECT current_user, current_database()")
            identity = cur.fetchone()
    finally:
        writer.close()

    assert identity is not None
    assert identity[0] == PRINCIPAL


# =============================================================================
# OMN-21920: the agent_* create migration converges a drifted agent_status_events
# =============================================================================
#
# These two proofs sit here, not in the OMN-15376 shape-drift module, on
# purpose. That module is collected and skipped in the sharded test splits, and
# the Skip Count Ratchet (OMN-18776) holds the skipped set to a shrink-only
# baseline, so a case added there turns the ratchet red. ``ephemeral_pg`` makes
# the splits deselect these two and the Migration Integration Test job execute
# them with ONEX_MIGRATION_PROOF_REQUIRE_PG=1, where a missing backend fails.

AGENT_ACTIONS_CREATE = (
    REPO_ROOT
    / "docker/migrations/forward/nodes/node_projection_agent_actions"
    / "0000_create_agent_observability_tables.sql"
)

# agent_status_events as it stood before correlation_id existed.
_DRIFTED_AGENT_STATUS_EVENTS = """
CREATE TABLE public.agent_status_events (
    agent_name VARCHAR(255),
    session_id VARCHAR(255),
    state VARCHAR(50),
    message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def _seed_drifted_agent_status_events(pg: EphemeralPostgres) -> None:
    seeded = pg.psql("-v", "ON_ERROR_STOP=1", "-c", _DRIFTED_AGENT_STATUS_EVENTS)
    assert seeded.returncode == 0, seeded.stderr


@pytest.mark.integration
@pytest.mark.ephemeral_pg
def test_unfixed_agent_actions_create_is_red_on_a_drifted_agent_status_events(
    ephemeral_postgres: EphemeralPostgres, tmp_path: Path
) -> None:
    """RED: with the guarded column additions removed, the index fails."""
    _seed_drifted_agent_status_events(ephemeral_postgres)
    unfixed_sql, removed = without_guarded_column_additions(
        AGENT_ACTIONS_CREATE.read_text(encoding="utf-8")
    )
    assert removed > 0, "no guarded column addition found - RED would be vacuous"
    unfixed = tmp_path / AGENT_ACTIONS_CREATE.name
    unfixed.write_text(unfixed_sql, encoding="utf-8")

    result = ephemeral_postgres.psql("-v", "ON_ERROR_STOP=1", "-f", str(unfixed))

    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert 'column "correlation_id" does not exist' in output, output


@pytest.mark.integration
@pytest.mark.ephemeral_pg
def test_agent_actions_create_converges_a_drifted_agent_status_events(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    """GREEN: the real file adds correlation_id and its index on the same table."""
    _seed_drifted_agent_status_events(ephemeral_postgres)

    result = ephemeral_postgres.psql(
        "-v", "ON_ERROR_STOP=1", "-f", str(AGENT_ACTIONS_CREATE)
    )

    assert result.returncode == 0, result.stdout + result.stderr
    conn = ephemeral_postgres.connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM information_schema.columns "
                "WHERE table_name = 'agent_status_events' "
                "AND column_name = 'correlation_id'"
            )
            assert cur.fetchone() == (1,)
            cur.execute(
                "SELECT count(*) FROM pg_indexes "
                "WHERE indexname = 'idx_agent_status_correlation'"
            )
            assert cur.fetchone() == (1,)
    finally:
        conn.close()
