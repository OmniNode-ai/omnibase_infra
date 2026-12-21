# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The C28 check reads the live consumer groups from a real Postgres (OMN-28024).

The C28 handler asks the runtime's database reader for the consumer groups that have a window
in the last ten minutes. This drives the shipped reader and its shipped query against a
throwaway cluster holding the analytics table: a group with a fresh window is live, a group
whose only window is an hour old is not, a group whose window opened but never closed inside
the span is not, and a cluster with no analytics table reads as a refusal that names the
failure, never as an empty (and so passing) lane.

Ticket: OMN-28024
"""

from __future__ import annotations

import pytest

from omnibase_infra.handlers._c28_lane_readers import (
    C28LiveGroupsReaderOverPostgresProvider,
)
from omnibase_infra.models.model_c28_bus_access import ModelC28BusAccess
from omnibase_infra.nodes.node_board_probe_effect.handlers._error_consumer_flow_input import (
    ConsumerFlowInputError,
)
from omnibase_infra.runtime.models.model_postgres_pool_config import (
    ModelPostgresPoolConfig,
)
from tests.integration.migrations.conftest import EphemeralPostgres

pytestmark = [
    pytest.mark.integration,
    pytest.mark.postgres,
    pytest.mark.ephemeral_pg,
]

_TABLE = """
create schema omninode_internal;
create table omninode_internal.consumer_flow_windows (
    consumer_group text not null,
    topic text not null,
    window_start timestamptz not null,
    window_end timestamptz not null
);
insert into omninode_internal.consumer_flow_windows values
    ('sample.live.consume.1', 't', now() - interval '4 minutes', now() - interval '2 minutes'),
    ('sample.live.consume.1', 't', now() - interval '3 hours', now() - interval '2 hours'),
    ('sample.stale.consume.1', 't', now() - interval '3 hours', now() - interval '2 hours'),
    ('sample.straddling.consume.1', 't', now() - interval '3 hours', now() - interval '1 minute');
"""


def _reader(cluster: EphemeralPostgres) -> C28LiveGroupsReaderOverPostgresProvider:
    config = ModelPostgresPoolConfig(
        host=cluster.socket_dir,
        port=cluster.port,
        user="postgres",
        database="postgres",
        min_size=1,
        max_size=1,
    )
    return C28LiveGroupsReaderOverPostgresProvider(
        config, ModelC28BusAccess(database_connect_timeout_seconds=20)
    )


def test_only_a_group_with_a_window_wholly_inside_the_last_ten_minutes_is_live(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    done = ephemeral_postgres.psql("-v", "ON_ERROR_STOP=1", "-c", _TABLE)
    assert done.returncode == 0, done.stderr

    assert _reader(ephemeral_postgres).live_groups() == ["sample.live.consume.1"]


def test_a_cluster_with_no_analytics_table_is_a_refusal_not_an_empty_lane(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    with pytest.raises(ConsumerFlowInputError) as caught:
        _reader(ephemeral_postgres).live_groups()

    assert "analytics read failed" in str(caught.value)
