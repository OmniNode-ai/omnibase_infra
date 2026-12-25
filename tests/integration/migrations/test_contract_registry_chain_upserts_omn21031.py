# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Chain test on real PostgreSQL: announced contract -> contracts row [OMN-21031].

The chain starts with a ``ModelContractRegisteredEvent`` that the kernel builds
from the node catalog and feeds to ``ContractRegistrationEventRouter`` in
process. Nothing here is faked between that event and the server: the reducer,
the persistence handlers, their SQL and the forward migrations are the real ones.

A row already on the lane has been through ``mark_stale``, which sets
``deregistered_at``. The next boot announces the contract again, so the upsert
must leave the row active and not deregistered.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import asyncpg
import pytest

from omnibase_infra.handlers.handler_package_announcer import build_registered_events
from omnibase_infra.models.node_announce.model_node_announcement_topic import (
    ModelNodeAnnouncementTopic,
)
from omnibase_infra.nodes.node_contract_persistence_effect.handlers.handler_postgres_contract_upsert import (
    HandlerPostgresContractUpsert,
)
from omnibase_infra.nodes.node_contract_persistence_effect.handlers.handler_postgres_mark_stale import (
    HandlerPostgresMarkStale,
)
from omnibase_infra.nodes.node_contract_persistence_effect.handlers.handler_postgres_topic_update import (
    HandlerPostgresTopicUpdate,
)
from omnibase_infra.nodes.node_contract_registry_reducer.contract_registration_event_router import (
    ContractRegistrationEventRouter,
)
from omnibase_infra.nodes.node_contract_registry_reducer.models import (
    ModelPayloadMarkStale,
)
from omnibase_infra.nodes.node_contract_registry_reducer.reducer import (
    ContractRegistryReducer,
)
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from tests.integration.migrations.conftest import EphemeralPostgres

_ROOT = Path(__file__).resolve().parents[3]
_FORWARD = _ROOT / "docker/migrations/forward"
_MIGRATIONS = (
    "001_registration_projection.sql",
    "005_create_contracts_topics.sql",
    "078_add_data_provenance_to_projection_tables.sql",
)
_NODES = _ROOT / "src/omnibase_infra/nodes"
_NODE = "node_contract_registry_reducer"


@pytest.fixture
async def pool(ephemeral_postgres: EphemeralPostgres) -> AsyncIterator[asyncpg.Pool]:
    for name in _MIGRATIONS:
        applied = ephemeral_postgres.psql(
            "-v", "ON_ERROR_STOP=1", "-f", str(_FORWARD / name)
        )
        assert applied.returncode == 0, applied.stdout + applied.stderr
    created = await asyncpg.create_pool(
        host=ephemeral_postgres.socket_dir,
        port=ephemeral_postgres.port,
        user="postgres",
        database="postgres",
        min_size=1,
        max_size=2,
    )
    assert created is not None
    try:
        yield created
    finally:
        await created.close()


async def _boot_announces(pool: asyncpg.Pool) -> None:
    """One boot: a fresh router is fed the events built from the real contract."""
    manifest = discover_contracts_from_paths([_NODES / _NODE / "contract.yaml"])
    assert manifest.total_errors == 0, manifest.errors
    router = ContractRegistrationEventRouter(
        container=MagicMock(),
        reducer=ContractRegistryReducer(),
        effect_handlers={
            "postgres.upsert_contract": HandlerPostgresContractUpsert(pool),
            "postgres.update_topic": HandlerPostgresTopicUpdate(pool),
        },
        event_bus=None,
        tick_interval_seconds=60,
    )
    correlation_id = uuid4()
    for event in build_registered_events(manifest.contracts, correlation_id):
        await router.register_announced(
            event, correlation_id, topic=ModelNodeAnnouncementTopic.suffix_for("main")
        )


async def _rows(pool: asyncpg.Pool) -> list[tuple[str, bool, bool]]:
    """(node_name, is_active, not deregistered) for every contracts row."""
    return [
        (r["node_name"], r["is_active"], r["deregistered_at"] is None)
        for r in await pool.fetch(
            "SELECT node_name, is_active, deregistered_at FROM contracts"
        )
    ]


@pytest.mark.ephemeral_pg
@pytest.mark.postgres
async def test_contract_registry_chain_upserts_an_active_row(
    pool: asyncpg.Pool,
) -> None:
    """AC1: the announced contract becomes an active row, on first and later boots."""
    await _boot_announces(pool)
    assert await _rows(pool) == [(_NODE, True, True)]

    later = datetime.now(UTC) + timedelta(hours=1)
    staled = await HandlerPostgresMarkStale(pool).handle(
        ModelPayloadMarkStale(
            correlation_id=uuid4(), stale_cutoff=later, checked_at=later
        )
    )
    assert staled.success, staled.error
    assert await _rows(pool) == [(_NODE, False, False)]

    await _boot_announces(pool)
    assert await _rows(pool) == [(_NODE, True, True)]
