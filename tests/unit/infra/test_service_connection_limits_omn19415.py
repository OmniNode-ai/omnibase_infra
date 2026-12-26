# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The main runtime's pools take their limit from the settings store (OMN-19415)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from importlib.resources import files
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.handlers.handler_db import HandlerDb
from omnibase_infra.models import model_db_connection_limit as limits
from omnibase_infra.models.model_db_connection_budget import (
    ModelDbConnectionBudget,
    ModelDbServiceConnections,
)
from omnibase_infra.models.model_db_connection_limit import ModelDbConnectionLimit
from omnibase_infra.runtime.models.model_postgres_pool_config import (
    ModelPostgresPoolConfig,
)

pytestmark = pytest.mark.unit

_OVERLAY = "runtime_database_connection_limits"
# The real opener, taken before the suite fixture replaces it.
_OPEN_STORE = limits._open_store
# Each pool opened through ``open_pool`` and the module that opens it.
_OPENED = {
    "baselines_compute": "runtime/service_kernel.py",
    "savings_correlation": "runtime/service_kernel.py",
    "dlq_plugin": "dlq/plugin_dlq.py",
    "context_audit_consumer": "services/observability/context_audit/consumer.py",
    "skill_lifecycle_consumer": "services/observability/skill_lifecycle/consumer.py",
    "infra_routing_decisions_consumer": "services/observability/infra_routing_decisions/consumer.py",
}


class _Store:
    def __init__(self, document: Mapping[str, object] | None) -> None:
        self.document = document

    async def read_current(self, overlay_id: str) -> object:
        assert overlay_id == _OVERLAY
        return None if self.document is None else {"document": self.document}


def _stored(monkeypatch: pytest.MonkeyPatch, document: object) -> None:
    monkeypatch.setattr(limits, "_open_store", lambda *_: _Store(document))


def test_covered_pools_declare_their_key() -> None:
    contract = files("omnibase_infra") / "contracts/database_connection_limits.yaml"
    declared = yaml.safe_load(contract.read_text(encoding="utf-8"))
    assert {n: s["key"] for n, s in declared["services"].items()} == {
        name: f"{_OVERLAY}.{name}.max_connections"
        for name in ("db_handler", "state_io", "contract_dependency", *_OPENED)
    }


@pytest.mark.parametrize(("service", "module"), sorted(_OPENED.items()))
def test_covered_pool_opens_through_the_stored_limit(service: str, module: str) -> None:
    source = (files("omnibase_infra") / module).read_text(encoding="utf-8")
    assert re.search(rf'open_pool\(\s*"{service}"', source)
    assert not re.search(r"\bm(?:in|ax)_size=\d", source.replace(">>>", ""))


@pytest.mark.asyncio
async def test_open_pool_takes_the_stored_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stored(monkeypatch, {"context_audit_consumer": {"max_connections": 1}})
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        await ModelDbConnectionLimit.open_pool("context_audit_consumer", "dsn")
    assert create.call_args.kwargs == {"dsn": "dsn", "min_size": 1, "max_size": 1}


@pytest.mark.asyncio
async def test_open_pool_refuses_by_key_name_and_opens_no_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stored(monkeypatch, {})
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        with pytest.raises(
            ProtocolConfigurationError,
            match=rf"{_OVERLAY}\.dlq_plugin\.max_connections",
        ):
            await ModelDbConnectionLimit.open_pool("dlq_plugin", "dsn")
    create.assert_not_called()


@pytest.mark.asyncio
async def test_db_handler_pool_takes_the_stored_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stored(monkeypatch, {"db_handler": {"max_connections": 7}})
    handler = HandlerDb(MagicMock())
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        await handler.initialize({"dsn": "postgresql://localhost/db"})
    assert create.call_args.kwargs["max_size"] == 7


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "document",
    [
        None,
        {},
        {"db_handler": {}},
        {"db_handler": {"max_connections": 0}},
        {"db_handler": {"max_connections": "7"}},
    ],
)
async def test_db_handler_refuses_by_key_name_and_opens_no_pool(
    monkeypatch: pytest.MonkeyPatch, document: object
) -> None:
    _stored(monkeypatch, document)
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        with pytest.raises(
            ProtocolConfigurationError,
            match=rf"{_OVERLAY}\.db_handler\.max_connections",
        ):
            await HandlerDb(MagicMock()).initialize(
                {"dsn": "postgresql://localhost/db"}
            )
    create.assert_not_called()


@pytest.mark.asyncio
async def test_no_declared_store_refuses_by_key_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(limits, "_open_store", _OPEN_STORE)
    with pytest.raises(
        ProtocolConfigurationError, match=r"\.state_io\.max_connections"
    ):
        await ModelDbConnectionLimit.read("state_io", {})


def _budget(server_limit: int) -> ModelDbConnectionBudget:
    return ModelDbConnectionBudget(
        server_max_connections=server_limit,
        reserved_connections=3,
        services=(
            ModelDbServiceConnections(
                service="db_handler", max_connections=10, rollout_copies=2
            ),
            ModelDbServiceConnections(
                service="state_io", max_connections=5, rollout_copies=2
            ),
        ),
    )


def test_budget_counts_every_rollout_copy_and_fits() -> None:
    assert _budget(33).total_connections == 30


def test_budget_refuses_naming_the_sum_and_the_server_limit() -> None:
    with pytest.raises(ProtocolConfigurationError, match=r"sum 30 .*server limit 32"):
        _budget(32)


@pytest.mark.asyncio
@pytest.mark.parametrize("service", ["state_io", "contract_dependency"])
async def test_runtime_pool_config_takes_the_stored_limit(
    monkeypatch: pytest.MonkeyPatch, service: str
) -> None:
    _stored(monkeypatch, {service: {"max_connections": 1}})
    limit = await ModelDbConnectionLimit.read(service)
    config = limit.apply(
        ModelPostgresPoolConfig(database="d", host="h", min_size=2, max_size=10)
    )
    assert (config.min_size, config.max_size) == (1, 1)


@pytest.mark.asyncio
async def test_state_io_pool_opens_with_the_declared_floor_and_stored_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stored(monkeypatch, {"state_io": {"max_connections": 4}})
    factory = ModelDbConnectionLimit.state_io_factory(
        ModelPostgresPoolConfig(database="d", host="h")
    )
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        await factory()
    assert (
        create.call_args.kwargs["min_size"],
        create.call_args.kwargs["max_size"],
    ) == (
        1,
        4,
    )
