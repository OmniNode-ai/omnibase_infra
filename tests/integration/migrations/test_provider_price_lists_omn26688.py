# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The table of the providers' own price lists, on a real database (OMN-26688 AC20).

The shipped SQL is driven through ``psql`` into an empty database. A node writes the lists
as ``omninode_runtime`` and the two writers of a run's cost and saving read them as the same
role. A price that a list does not state must stay empty: a stored 0 would make a paid run
look free. Nobody may delete a row, because a model that left the list is still priced, with
the date of its last read.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from decimal import Decimal
from pathlib import Path

import psycopg2
import psycopg2.errors
import pytest

from omnibase_infra.topology import load_topology_profile
from omnibase_infra.topology.application_database import SUPPORTED_TOPOLOGY_PROFILES
from omnibase_infra.validation.omninode_internal_live_acl import declared_acl
from tests.integration.migrations.conftest import EphemeralPostgres

pytestmark = [pytest.mark.integration, pytest.mark.postgres, pytest.mark.ephemeral_pg]

Connection = psycopg2.extensions.connection

_CHAIN = (
    Path(__file__).resolve().parents[3]
    / "docker/migrations/forward/nodes/node_provider_price_refresh_effect"
)
_FILES = [
    "0001_create_provider_price_lists.sql",
    "0002_grant_omninode_runtime_provider_price_lists.sql",
]
_TABLE = "omninode_internal.provider_price_lists"
_ALLOWED = {"SELECT", "INSERT", "UPDATE"}
_ALL = _ALLOWED | {"DELETE", "TRUNCATE", "REFERENCES", "TRIGGER"}
#: What the node writes for one model, on a table that may hold the model already.
_WRITE = """
    INSERT INTO omninode_internal.provider_price_lists
        (provider, model_id, input_usd_per_million, output_usd_per_million,
         context_tokens, max_output_tokens, read_at)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (provider, model_id) DO UPDATE SET
        input_usd_per_million = EXCLUDED.input_usd_per_million,
        output_usd_per_million = EXCLUDED.output_usd_per_million,
        context_tokens = EXCLUDED.context_tokens,
        max_output_tokens = EXCLUDED.max_output_tokens,
        read_at = EXCLUDED.read_at
"""
_READ = """
    SELECT provider, input_usd_per_million, output_usd_per_million, context_tokens
    FROM omninode_internal.provider_price_lists WHERE model_id = %s ORDER BY provider
"""
_MONDAY, _TUESDAY = "2026-12-28T06:00:00Z", "2026-12-29T06:00:00Z"


@pytest.fixture
def migrated(
    ephemeral_postgres: EphemeralPostgres,
) -> Iterator[Callable[[int], Connection]]:
    """Apply the first ``count`` shipped files and connect as the runtime's role."""
    opened: list[Connection] = []

    def apply(count: int) -> Connection:
        prepared = ephemeral_postgres.psql(
            "-v",
            "ON_ERROR_STOP=1",
            "-c",
            "CREATE SCHEMA IF NOT EXISTS omninode_internal;"
            "DO $$ BEGIN CREATE ROLE omninode_runtime NOLOGIN;"
            " EXCEPTION WHEN duplicate_object THEN NULL; END $$;",
        )
        assert prepared.returncode == 0, prepared.stderr
        files = sorted(_CHAIN.glob("*.sql"))
        assert [path.name for path in files] == _FILES
        for path in files[:count]:
            result = ephemeral_postgres.psql("-v", "ON_ERROR_STOP=1", "-f", str(path))
            assert result.returncode == 0, f"{path.name}: {result.stderr}"
        conn = ephemeral_postgres.connect()
        conn.autocommit = True
        opened.append(conn)
        with conn.cursor() as cur:
            cur.execute("SET ROLE omninode_runtime")
        return conn

    yield apply
    for conn in opened:
        conn.close()


def test_the_runtime_writes_renews_and_reads_a_list_and_the_step_can_run_twice(
    migrated: Callable[[int], Connection],
) -> None:
    with migrated(2).cursor() as cur:
        cur.execute(_WRITE, ("openrouter", "m", "0.06", "1.96", 262144, 8192, _MONDAY))
        cur.execute(_WRITE, ("openrouter", "m", "0.05", "1.9", 262144, None, _TUESDAY))
        # The same model name of another provider is another row, with its own price.
        cur.execute(_WRITE, ("opencode", "m", "0.00001", "200", None, None, _MONDAY))
    with migrated(2).cursor() as cur:
        cur.execute(_READ, ("m",))
        assert cur.fetchall() == [
            ("opencode", Decimal("0.00001"), Decimal(200), None),
            ("openrouter", Decimal("0.05"), Decimal("1.9"), 262144),
        ]


def test_a_price_that_the_list_does_not_state_stays_empty(
    migrated: Callable[[int], Connection],
) -> None:
    with migrated(2).cursor() as cur:
        cur.execute(_WRITE, ("openrouter", "auto", None, None, None, None, _MONDAY))
        cur.execute(_READ, ("auto",))
        assert cur.fetchall() == [("openrouter", None, None, None)]


@pytest.mark.parametrize("price", ["-1", "NaN", "Infinity"])
@pytest.mark.parametrize("prices", ["{0} 1", "1 {0}"], ids=["input", "output"])
def test_a_price_that_no_run_can_be_counted_at_is_refused(
    migrated: Callable[[int], Connection], prices: str, price: str
) -> None:
    row = ("openrouter", "m", *prices.format(price).split(), None, None, _MONDAY)
    with migrated(2).cursor() as cur, pytest.raises(psycopg2.errors.CheckViolation):
        cur.execute(_WRITE, row)


def test_a_price_without_the_time_of_its_read_is_refused(
    migrated: Callable[[int], Connection],
) -> None:
    with migrated(2).cursor() as cur, pytest.raises(psycopg2.errors.NotNullViolation):
        cur.execute(_WRITE, ("openrouter", "m", "1", "1", None, None, None))


def test_the_runtime_holds_what_every_topology_file_declares_and_nothing_more(
    migrated: Callable[[int], Connection],
) -> None:
    with migrated(2).cursor() as cur:
        held = set()
        for privilege in sorted(_ALL):
            cur.execute("SELECT has_table_privilege(%s, %s)", (_TABLE, privilege))
            if cur.fetchall() == [(True,)]:
                held.add(privilege)
    assert held == _ALLOWED
    for profile in sorted(SUPPORTED_TOPOLOGY_PROFILES):
        declared = {
            (principal, privilege)
            for principal, relation, privilege in declared_acl(
                load_topology_profile(profile)
            ).table_grants
            if relation == "provider_price_lists"
        }
        assert declared == {("omninode_runtime", p) for p in held}, profile


def test_without_the_grant_file_the_runtime_is_refused(
    migrated: Callable[[int], Connection],
) -> None:
    """The control: the rights come from the second file and from nothing else."""
    conn = migrated(1)
    with conn.cursor() as cur:
        cur.execute("RESET ROLE")
        cur.execute("GRANT USAGE ON SCHEMA omninode_internal TO omninode_runtime")
        cur.execute("SET ROLE omninode_runtime")
        with pytest.raises(psycopg2.errors.InsufficientPrivilege):
            cur.execute(_READ, ("m",))
