# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-15797: the state store's load and update name the customer.

Two customers and one row key, against a real Postgres. The table is built from
the forward migrations under a name of this module's own and dropped afterwards.

The database is ``OMNIBASE_INFRA_DB_URL``, or ``INTEGRATION_POSTGRES_*`` where
that is unset (the variables the repo evidence job exports for its Postgres
service). The module skips when neither is set or the server is unreachable.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import asyncpg
import pytest

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    _make_stateful_dispatch_callback,
)
from omnibase_infra.runtime.models.model_postgres_pool_config import (
    ModelPostgresPoolConfig,
)
from omnibase_infra.runtime.providers.provider_postgres_pool import (
    ProviderPostgresPool,
)
from omnibase_infra.runtime.state_io.state_store_adapter import (
    CONTEXTVAR_STATE_IO_ROWS,
    StateStoreAdapter,
)
from tests.helpers.util_postgres import PostgresConfig, check_postgres_reachable

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


def _database_config() -> PostgresConfig:
    if os.getenv("OMNIBASE_INFRA_DB_URL") or not os.getenv("INTEGRATION_POSTGRES_HOST"):
        return PostgresConfig.from_env()
    return PostgresConfig(
        host=os.environ["INTEGRATION_POSTGRES_HOST"],
        port=int(os.getenv("INTEGRATION_POSTGRES_PORT", "5432")),
        database=os.getenv("INTEGRATION_POSTGRES_DB", "omnibase_infra"),
        user=os.getenv("INTEGRATION_POSTGRES_USER", "postgres"),
        password=os.getenv("INTEGRATION_POSTGRES_PASSWORD"),
    )


_CONFIG = _database_config()
_MIGRATIONS = Path(__file__).resolve().parents[3] / "docker" / "migrations" / "forward"
_CUSTOMER_A = "820272f9-4aaf-5add-a2df-0af942852ab2"
_CUSTOMER_B = "3f0c6a1e-6c9a-4a38-9d38-1f9f4b6f7a11"


@pytest.fixture
async def table() -> AsyncIterator[str]:
    if not _CONFIG.is_configured or not check_postgres_reachable(_CONFIG):
        pytest.skip(
            "PostgreSQL not available (set OMNIBASE_INFRA_DB_URL or "
            "INTEGRATION_POSTGRES_HOST)"
        )
    name = f"dws15797_{uuid4().hex[:8]}"
    connection = await asyncpg.connect(_CONFIG.build_dsn(), timeout=10.0)
    try:
        for migration in (
            "090_create_delegation_workflow_state.sql",
            "093_add_delegation_workflow_state_outbox_columns.sql",
        ):
            sql = (_MIGRATIONS / migration).read_text(encoding="utf-8")
            await connection.execute(sql.replace("delegation_workflow_state", name))
        yield name
    finally:
        await connection.execute(f"DROP TABLE IF EXISTS {name}")
        await connection.execute(f"DROP FUNCTION IF EXISTS refresh_{name}_updated_at()")
        await connection.close()


@pytest.fixture
async def adapter(table: str) -> AsyncIterator[StateStoreAdapter]:
    dsn = _CONFIG.build_dsn()
    provider = ProviderPostgresPool(
        ModelPostgresPoolConfig.from_dsn(dsn, min_size=1, max_size=5)
    )
    store = StateStoreAdapter(dsn, table=table, pool_factory=provider.create)
    try:
        yield store
    finally:
        await store.close()


async def _seed(store: StateStoreAdapter, key: str, customer: str) -> str:
    payload = json.dumps({"tenant_id": customer, "state": "RECEIVED"})
    assert await store.seed(
        key,
        tenant_id=customer,
        state="RECEIVED",
        in_flight=False,
        payload_json=payload,
    )
    return payload


async def _update(store: StateStoreAdapter, key: str, customer: str) -> int:
    return await store.cas_update(
        key,
        tenant_id=customer,
        state="COMPLETED",
        in_flight=False,
        payload_json=json.dumps({"tenant_id": customer, "state": "COMPLETED"}),
        expected_version=0,
    )


async def test_load_returns_a_row_only_to_the_customer_it_names(
    adapter: StateStoreAdapter,
) -> None:
    key = str(uuid4())
    await _seed(adapter, key, _CUSTOMER_A)

    assert await adapter.load(key, tenant_id=_CUSTOMER_B) is None
    own = await adapter.load(key, tenant_id=_CUSTOMER_A)
    assert own is not None
    assert json.loads(own[0])["tenant_id"] == _CUSTOMER_A
    assert await adapter.load(key) == own


async def test_update_changes_only_the_named_customers_row(
    adapter: StateStoreAdapter,
) -> None:
    key = str(uuid4())
    await _seed(adapter, key, _CUSTOMER_A)

    assert await _update(adapter, key, _CUSTOMER_B) == 0
    unchanged = await adapter.load(key)
    assert unchanged is not None
    assert json.loads(unchanged[0]) == {"tenant_id": _CUSTOMER_A, "state": "RECEIVED"}
    assert unchanged[1] == 0

    assert await _update(adapter, key, _CUSTOMER_A) == 1


async def test_a_row_with_no_customer_recorded_is_read_and_changed(
    adapter: StateStoreAdapter,
) -> None:
    key = str(uuid4())
    await _seed(adapter, key, "")

    assert await adapter.load(key, tenant_id=_CUSTOMER_A) is not None
    assert await _update(adapter, key, _CUSTOMER_A) == 1
    assert await adapter.load(key, tenant_id=_CUSTOMER_B) is None


class _NoWriteCodec:
    def flush(self, cid: str) -> str | None:
        return None


@pytest.mark.parametrize(
    ("customer", "sees_the_row"), [(_CUSTOMER_A, True), (_CUSTOMER_B, False)]
)
async def test_dispatch_hands_the_handler_only_its_own_customers_row(
    adapter: StateStoreAdapter, table: str, customer: str, sees_the_row: bool
) -> None:
    key = uuid4()
    stored = await _seed(adapter, str(key), _CUSTOMER_A)
    observed: list[tuple[str | None, int]] = []

    class _ObservingHandler:
        async def handle(self, envelope: object) -> None:
            rows = CONTEXTVAR_STATE_IO_ROWS.get()
            assert rows is not None
            observed.append(rows[str(key)])

    with (
        patch.dict("os.environ", {"OMNIBASE_INFRA_DB_URL": _CONFIG.build_dsn()}),
        patch(
            "omnibase_infra.runtime.auto_wiring.handler_wiring._import_handler_class",
            return_value=_NoWriteCodec,
        ),
        patch(
            "omnibase_infra.runtime.auto_wiring.handler_wiring.StateStoreAdapter",
            return_value=adapter,
        ),
    ):
        dispatch = _make_stateful_dispatch_callback(
            _ObservingHandler(),
            None,
            {
                "database": "omnibase_infra",
                "table": table,
                "key": "correlation_id",
                "codec": {"module": __name__, "name": "_NoWriteCodec"},
            },
        )
        envelope: ModelEventEnvelope[object] = ModelEventEnvelope(
            payload={"correlation_id": str(key)},
            correlation_id=UUID(str(key)),
            tenant_id=customer,
        )
        await dispatch(envelope)

    assert len(observed) == 1
    if sees_the_row:
        payload, version = observed[0]
        assert payload is not None
        assert json.loads(payload) == json.loads(stored)
        assert version == 0
    else:
        assert observed[0] == (None, 0)
