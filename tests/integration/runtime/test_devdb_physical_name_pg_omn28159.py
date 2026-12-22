# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28159: the identity check attests the deployment's own database on real Postgres.

The unit tests stand in a fake cursor for ``SELECT current_user,
current_database()``. This proof runs that query on a throwaway PostgreSQL
cluster that holds both the topology's database (``omnidash_analytics``) and the
cloud dev one (``omnidash_analytics_dev``), with every principal the target's
bindings name as a login role, so the database name each session reports is the
server's own answer.

Failure modes it catches on the real path:
- the deployment selects its database and a session to that database is still
  refused, which is the cloud dev defect (AC1);
- the selection loosens the check so a session to the other database passes (AC2);
- with no selection, a session to the dev database passes instead of being
  refused (AC3, and the defect's reproduction).
"""

from __future__ import annotations

from collections.abc import Iterator
from urllib.parse import quote

import psycopg2
import pytest

from omnibase_infra.models.model_deployment_database import (
    DEPLOYMENT_PHYSICAL_DATABASE_ENV,
)
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    ProjectionBindingConnections,
    ProjectionDatabaseTarget,
)
from omnibase_infra.topology.application_database import (
    APPLICATION_DATABASE_PHYSICAL_NAME,
)
from tests.helpers.application_db_topology import projection_database_target
from tests.integration.migrations.conftest import EphemeralPostgres

pytestmark = pytest.mark.integration

_DEV_DATABASE = "omnidash_analytics_dev"


def _target() -> ProjectionDatabaseTarget:
    return projection_database_target("generation_events", schema="omninode_internal")


def _dsn(pg: EphemeralPostgres, role: str, dbname: str) -> str:
    return (
        f"postgresql://{role}@/{dbname}"
        f"?host={quote(pg.socket_dir, safe='')}&port={pg.port}"
    )


@pytest.fixture
def cluster(ephemeral_postgres: EphemeralPostgres) -> EphemeralPostgres:
    principals = {binding.principal for binding in _target().bindings}
    admin = ephemeral_postgres.connect()
    admin.autocommit = True
    with admin.cursor() as cur:
        for role in sorted(principals):
            cur.execute(f"CREATE ROLE {role} LOGIN")
        cur.execute(f"CREATE DATABASE {APPLICATION_DATABASE_PHYSICAL_NAME}")
        cur.execute(f"CREATE DATABASE {_DEV_DATABASE}")
    admin.close()
    return ephemeral_postgres


@pytest.fixture
def opened() -> Iterator[list[ProjectionBindingConnections]]:
    owned: list[ProjectionBindingConnections] = []
    yield owned
    for connections in owned:
        connections.close()


def _connections(
    pg: EphemeralPostgres,
    target: ProjectionDatabaseTarget,
    dbname: str,
    owned: list[ProjectionBindingConnections],
) -> ProjectionBindingConnections:
    urls = {
        binding.binding_ref: _dsn(pg, binding.principal, dbname)
        for binding in target.bindings
    }
    connections = ProjectionBindingConnections(urls, target, psycopg2)
    owned.append(connections)
    return connections


def _server_database(conn: object) -> str:
    assert isinstance(conn, psycopg2.extensions.connection)
    with conn.cursor() as cur:
        cur.execute("SELECT current_database()")
        row = cur.fetchone()
    assert row is not None
    return str(row[0])


def test_devdb_physical_name_pg_dev_selection_attests_dev_sessions(
    cluster: EphemeralPostgres,
    opened: list[ProjectionBindingConnections],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DEPLOYMENT_PHYSICAL_DATABASE_ENV, _DEV_DATABASE)
    target = _target()
    connections = _connections(cluster, target, _DEV_DATABASE, opened)

    for binding in target.bindings:
        assert _server_database(connections.get(binding)) == _DEV_DATABASE


def test_devdb_physical_name_pg_dev_selection_refuses_topology_database(
    cluster: EphemeralPostgres,
    opened: list[ProjectionBindingConnections],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DEPLOYMENT_PHYSICAL_DATABASE_ENV, _DEV_DATABASE)
    target = _target()
    connections = _connections(
        cluster, target, APPLICATION_DATABASE_PHYSICAL_NAME, opened
    )

    for binding in target.bindings:
        with pytest.raises(PermissionError, match=_DEV_DATABASE):
            connections.get(binding)


def test_devdb_physical_name_pg_no_selection_refuses_dev_sessions(
    cluster: EphemeralPostgres,
    opened: list[ProjectionBindingConnections],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DEPLOYMENT_PHYSICAL_DATABASE_ENV, raising=False)
    target = _target()
    refused = _connections(cluster, target, _DEV_DATABASE, opened)
    accepted = _connections(cluster, target, APPLICATION_DATABASE_PHYSICAL_NAME, opened)

    for binding in target.bindings:
        with pytest.raises(
            PermissionError, match=f"'{APPLICATION_DATABASE_PHYSICAL_NAME}'\\)"
        ):
            refused.get(binding)
        assert (
            _server_database(accepted.get(binding))
            == APPLICATION_DATABASE_PHYSICAL_NAME
        )
