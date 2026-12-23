# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28159: a deployment names its own application database for the identity check.

Cloud dev and cloud staging share one database topology profile, whose
application database is ``omnidash_analytics``. They sit on one RDS instance, so
dev's database is ``omnidash_analytics_dev``, and before this change every dev
connection on the ``tenant_projection`` binding failed the identity check in
``ProjectionBindingConnections.get``.

Failure modes these tests catch:
- dev selects its database and the check still expects the topology name (AC1);
- a selection loosens the check so another database passes (AC2);
- no selection changes today's expected identity on any profile (AC3);
- an unlisted selection is accepted instead of refused when the bindings
  resolve (AC3).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from omnibase_infra.models.model_deployment_database import (
    DEPLOYMENT_PHYSICAL_DATABASE_ALTERNATES,
    DEPLOYMENT_PHYSICAL_DATABASE_ENV,
)
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    ProjectionBindingConnections,
    ProjectionDatabaseTarget,
)
from omnibase_infra.topology.application_database import (
    APPLICATION_DATABASE_PHYSICAL_NAME,
)
from tests.helpers.application_db_topology import (
    projection_database_target,
    projection_database_urls,
)

pytestmark = pytest.mark.unit

_DEV_DATABASE = "omnidash_analytics_dev"


def _target() -> ProjectionDatabaseTarget:
    return projection_database_target("generation_events", schema="omninode_internal")


def _psycopg2(principal: str, database: str) -> tuple[MagicMock, MagicMock]:
    cursor = MagicMock()
    cursor.fetchone.return_value = (principal, database)
    cursor_context = MagicMock()
    cursor_context.__enter__.return_value = cursor
    conn = MagicMock()
    conn.closed = False
    conn.cursor.return_value = cursor_context
    module = MagicMock()
    module.connect.return_value = conn
    return module, conn


def _connections(
    target: ProjectionDatabaseTarget, module: MagicMock
) -> ProjectionBindingConnections:
    return ProjectionBindingConnections(
        projection_database_urls(target, "postgresql://fixture"), target, module
    )


def _select(monkeypatch: pytest.MonkeyPatch, name: str | None) -> None:
    if name is None:
        monkeypatch.delenv(DEPLOYMENT_PHYSICAL_DATABASE_ENV, raising=False)
    else:
        monkeypatch.setenv(DEPLOYMENT_PHYSICAL_DATABASE_ENV, name)


def test_devdb_physical_name_dev_selection_attests_dev_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _select(monkeypatch, _DEV_DATABASE)
    target = _target()
    binding = target.bindings[0]
    module, conn = _psycopg2(binding.principal, _DEV_DATABASE)

    assert _connections(target, module).get(binding) is conn
    conn.close.assert_not_called()


@pytest.mark.parametrize("connected", ["omnidash_analytics", "retired_database"])
def test_devdb_physical_name_dev_selection_refuses_any_other_database(
    monkeypatch: pytest.MonkeyPatch, connected: str
) -> None:
    _select(monkeypatch, _DEV_DATABASE)
    target = _target()
    binding = target.bindings[0]
    module, conn = _psycopg2(binding.principal, connected)

    with pytest.raises(PermissionError, match=_DEV_DATABASE):
        _connections(target, module).get(binding)
    conn.close.assert_called_once_with()


@pytest.mark.parametrize("selection", [None, "", "  ", "omnidash_analytics"])
def test_devdb_physical_name_no_selection_keeps_topology_name(
    monkeypatch: pytest.MonkeyPatch, selection: str | None
) -> None:
    _select(monkeypatch, selection)
    target = _target()
    binding = target.bindings[0]

    module, conn = _psycopg2(binding.principal, "omnidash_analytics")
    assert _connections(target, module).get(binding) is conn

    module, conn = _psycopg2(binding.principal, _DEV_DATABASE)
    with pytest.raises(PermissionError, match="'omnidash_analytics'\\)"):
        _connections(target, module).get(binding)


@pytest.mark.parametrize(
    "selection", ["omnidash_analytics_typo", "omnibase_infra", "OMNIDASH_ANALYTICS_DEV"]
)
def test_devdb_physical_name_unlisted_selection_refuses_when_bindings_resolve(
    monkeypatch: pytest.MonkeyPatch, selection: str
) -> None:
    _select(monkeypatch, selection)

    with pytest.raises(ValueError, match=DEPLOYMENT_PHYSICAL_DATABASE_ENV):
        _target()


def test_devdb_physical_name_alternates_qualify_the_application_database() -> None:
    """The alternates map cannot drift from the topology name it qualifies."""
    assert set(DEPLOYMENT_PHYSICAL_DATABASE_ALTERNATES) == {
        APPLICATION_DATABASE_PHYSICAL_NAME
    }
    for alternates in DEPLOYMENT_PHYSICAL_DATABASE_ALTERNATES.values():
        assert APPLICATION_DATABASE_PHYSICAL_NAME not in alternates
