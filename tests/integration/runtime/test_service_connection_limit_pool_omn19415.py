# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A pool opened by service name is bounded by the stored limit (OMN-19415).

Runs against a real Postgres: the declared key file, the limit read, the pool
provider and asyncpg. Only the settings store is the suite's stand-in.
"""

from __future__ import annotations

import pytest

from omnibase_infra.models.model_db_connection_limit import ModelDbConnectionLimit
from tests.helpers.util_postgres import PostgresConfig, check_postgres_reachable

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


async def test_pool_opened_by_service_name_takes_the_stored_limit() -> None:
    postgres = PostgresConfig.from_env()
    if not postgres.is_configured or not check_postgres_reachable(postgres):
        pytest.skip("PostgreSQL not configured or not reachable")

    limit = await ModelDbConnectionLimit.read("dlq_plugin")
    pool = await ModelDbConnectionLimit.open_pool("dlq_plugin", postgres.build_dsn())
    try:
        assert pool.get_max_size() == limit.max_connections
        assert pool.get_min_size() == 1
        assert await pool.fetchval("SELECT 1") == 1
    finally:
        await pool.close()
