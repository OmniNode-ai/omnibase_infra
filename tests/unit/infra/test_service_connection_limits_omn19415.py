# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The main runtime's pools take their limit from the settings store (OMN-19415)."""

from __future__ import annotations

import asyncio
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from importlib.resources import files
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
import yaml

from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.handlers import handler_consume_bound
from omnibase_infra.handlers.handler_db import HandlerDb
from omnibase_infra.models import model_db_connection_limit as limits
from omnibase_infra.models.model_db_connection_budget import (
    ModelDbConnectionBudget,
)
from omnibase_infra.models.model_db_connection_limit import ModelDbConnectionLimit
from omnibase_infra.models.model_db_pool_limit import ModelDbPoolLimit
from omnibase_infra.runtime.auto_wiring import handler_wiring
from omnibase_infra.runtime.dependency_materializer import DependencyMaterializer
from omnibase_infra.runtime.models.model_materializer_config import (
    ModelMaterializerConfig,
)
from omnibase_infra.runtime.models.model_postgres_pool_config import (
    ModelPostgresPoolConfig,
)

pytestmark = pytest.mark.unit

_OVERLAY = "runtime_database_connection_limits"
# The real opener, taken before the suite fixture replaces it.
_OPEN_STORE = limits._open_store
# Each pool opened through ``open_pool``, the module that opens it and its DSN.
_OBSERVABILITY = "services/observability"
_OPENED = {
    "baselines_compute": ("runtime/service_kernel.py", "_baselines_dsn"),
    "savings_correlation": ("runtime/service_kernel.py", "_savings_dsn"),
    "dlq_plugin": ("dlq/plugin_dlq.py", "self._dsn"),
    "context_audit_consumer": (
        f"{_OBSERVABILITY}/context_audit/consumer.py",
        "self.config.postgres_dsn",
    ),
    "skill_lifecycle_consumer": (
        f"{_OBSERVABILITY}/skill_lifecycle/consumer.py",
        "self.config.postgres_dsn",
    ),
    "infra_routing_decisions_consumer": (
        f"{_OBSERVABILITY}/infra_routing_decisions/consumer.py",
        "self.config.postgres_dsn",
    ),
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
    # A pool opened by name is given its idle floor here: one connection.
    assert {
        name: declared["services"][name]["min_connections"]
        for name in ("state_io", *_OPENED)
    } == dict.fromkeys(("state_io", *_OPENED), 1)


@pytest.mark.parametrize("service", sorted(_OPENED))
def test_covered_pool_opens_through_the_stored_limit(service: str) -> None:
    module, dsn = _OPENED[service]
    source = (files("omnibase_infra") / module).read_text(encoding="utf-8")
    call = rf'await ModelDbConnectionLimit\.open_pool\(\s*"{service}", {re.escape(dsn)}'
    assert len(re.findall(rf"{call}\s*\)", source)) == 1
    assert not re.search(r"\bm(?:in|ax)_size=\d", source.replace(">>>", ""))


@pytest.mark.asyncio
async def test_open_pool_takes_the_stored_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stored(monkeypatch, {"context_audit_consumer": {"max_connections": 1}})
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        await ModelDbConnectionLimit.open_pool(
            "context_audit_consumer", "postgresql://u@h:5433/d?sslmode=require"
        )
    opened = create.call_args.kwargs
    assert (opened["host"], opened["port"], opened["database"]) == ("h", 5433, "d")
    assert opened["ssl"] == "require"
    assert (opened["min_size"], opened["max_size"]) == (1, 1)


@pytest.mark.asyncio
async def test_open_pool_verifies_the_server_with_the_dsn_certificate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stored(monkeypatch, {"dlq_plugin": {"max_connections": 2}})
    with (
        patch("asyncpg.create_pool", new_callable=AsyncMock) as create,
        patch("ssl.create_default_context") as context,
    ):
        await ModelDbConnectionLimit.open_pool(
            "dlq_plugin",
            "postgresql://u@h/d?sslmode=verify-full&sslrootcert=/ca/root.pem",
        )
    context.assert_called_once_with(cafile="/ca/root.pem")
    assert create.call_args.kwargs["ssl"] is context.return_value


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
        # YAML's true is an int to Python, and would read as a limit of one.
        {"db_handler": {"max_connections": True}},
        {"state_io": {"max_connections": 7}},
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
async def test_a_service_without_a_declared_key_refuses_by_its_name() -> None:
    with pytest.raises(ProtocolConfigurationError, match="unlisted declares no"):
        await ModelDbConnectionLimit.read("unlisted")


@pytest.mark.asyncio
async def test_no_declared_store_refuses_by_key_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(limits, "_open_store", _OPEN_STORE)
    with pytest.raises(
        ProtocolConfigurationError,
        match=rf"{_OVERLAY}\.state_io\.max_connections .*{_OVERLAY}: .*"
        r"ONEX_SETTINGS_STORE_KIND.*ONEX_SETTINGS_STORE_ABSENT",
    ):
        await ModelDbConnectionLimit.read("state_io", {})


# The name of the store kind's second input, and a stand-in for its value.
_CREDENTIAL_INPUT = "ONEX_SETTINGS_STORE_" + "PASSWORD"
_DECLARED = {
    "ONEX_SETTINGS_STORE_KIND": "store_fake",
    "ONEX_SETTINGS_STORE_ADDRESS": "store-address",
    _CREDENTIAL_INPUT: "fixture-credential",
}


class _Backend:
    """The shape a ``store_*`` plugin registers under ``onex.backends``."""

    spec = SimpleNamespace(
        inputs=("ONEX_SETTINGS_STORE_ADDRESS",), secrets=(_CREDENTIAL_INPUT,)
    )

    def __init__(self) -> None:
        self.store: object = _Store({"state_io": {"max_connections": 6}})
        self.builds: list[dict[str, str]] = []

    def build(self, inputs: Mapping[str, str], secrets: Mapping[str, str]) -> object:
        self.builds.append({**inputs, **secrets})
        return self.store


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> _Backend:
    """A registered store backend, reached by the real opener."""
    fake = _Backend()

    def points(*, group: str, name: str) -> tuple[SimpleNamespace, ...]:
        registered = (group, name) == ("onex.backends", "store_fake")
        return (SimpleNamespace(load=lambda: lambda: fake),) if registered else ()

    monkeypatch.setattr(handler_consume_bound, "entry_points", points)
    monkeypatch.setattr(limits, "_open_store", _OPEN_STORE)
    return fake


_INPUTS = {name: _DECLARED[name] for name in list(_DECLARED)[1:]}


@pytest.mark.asyncio
async def test_limit_is_read_through_the_store_the_process_declares(
    monkeypatch: pytest.MonkeyPatch, backend: _Backend
) -> None:
    for name, value in _DECLARED.items():
        monkeypatch.setenv(name, value)
    limit = await ModelDbConnectionLimit.read("state_io")
    assert limit.max_connections == 6
    assert backend.builds == [_INPUTS]


_OWN_PROCESS = """
import asyncio, importlib, sys, types
importlib.import_module(sys.argv[1])
import importlib.metadata as metadata
from omnibase_infra.models.model_db_connection_limit import ModelDbConnectionLimit

class Store:
    async def read_current(self, overlay_id):
        return {"document": {sys.argv[2]: {"max_connections": 6}}}

backend = types.SimpleNamespace(
    spec=types.SimpleNamespace(inputs=(), secrets=()), build=lambda *_: Store()
)
point = types.SimpleNamespace(load=lambda: lambda: backend)
real = metadata.entry_points
metadata.entry_points = lambda **k: (
    (point,) if k.get("name") == "store_fake" else real(**k)
)
limit = asyncio.run(
    ModelDbConnectionLimit.read(sys.argv[2], {"ONEX_SETTINGS_STORE_KIND": "store_fake"})
)
print("limit", limit.max_connections)
"""


@pytest.mark.parametrize(
    "service", sorted(name for name in _OPENED if name.endswith("_consumer"))
)
def test_a_consumer_in_its_own_process_reads_its_limit(service: str) -> None:
    """These consumers run alone, without the auto-wiring a kernel loads first."""
    module = _OPENED[service][0].removesuffix(".py").replace("/", ".")
    ran = subprocess.run(
        [sys.executable, "-c", _OWN_PROCESS, f"omnibase_infra.{module}", service],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert ran.stdout.splitlines()[-1:] == ["limit 6"], ran.stderr[-2000:]


@pytest.mark.asyncio
async def test_limit_is_read_through_the_given_inputs_not_the_process(
    monkeypatch: pytest.MonkeyPatch, backend: _Backend
) -> None:
    monkeypatch.setenv("ONEX_SETTINGS_STORE_KIND", "store_of_the_process")
    monkeypatch.setenv("ONEX_SETTINGS_STORE_ADDRESS", "address-of-the-process")
    limit = await ModelDbConnectionLimit.read("state_io", _DECLARED)
    assert limit.max_connections == 6
    assert backend.builds == [_INPUTS]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", sorted(_INPUTS))
async def test_a_store_input_that_is_missing_refuses_by_its_name(
    backend: _Backend, missing: str
) -> None:
    inputs = {n: v for n, v in _DECLARED.items() if n != missing}
    with pytest.raises(
        ProtocolConfigurationError,
        match=rf"{_OVERLAY}\.state_io\.max_connections .*{_OVERLAY}: .*{missing} is",
    ):
        await ModelDbConnectionLimit.read("state_io", inputs)
    assert backend.builds == []


@pytest.mark.asyncio
async def test_a_failed_read_names_the_failure_by_type_and_not_by_its_text(
    backend: _Backend,
) -> None:
    backend.store = SimpleNamespace(
        read_current=AsyncMock(
            side_effect=ConnectionError("login ada at store.invalid")
        )
    )
    with pytest.raises(ProtocolConfigurationError) as refused:
        await ModelDbConnectionLimit.read("state_io", _DECLARED)
    text = str(refused.value)
    assert f"{_OVERLAY}.state_io.max_connections (ConnectionError)" in text
    assert "ada" not in text
    assert "store.invalid" not in text


@pytest.mark.asyncio
async def test_a_store_that_never_answers_refuses_within_the_declared_wait(
    monkeypatch: pytest.MonkeyPatch, backend: _Backend
) -> None:
    async def silent(_: str) -> object:
        return await asyncio.Event().wait()

    backend.store = SimpleNamespace(read_current=silent)
    monkeypatch.setattr(
        limits, "TIMEOUTS", SimpleNamespace(database_query_seconds=0.01)
    )
    with pytest.raises(
        ProtocolConfigurationError,
        match=rf"{_OVERLAY}\.state_io\.max_connections \(TimeoutError\)",
    ):
        async with asyncio.timeout(5):
            await ModelDbConnectionLimit.read("state_io", _DECLARED)


def _budget(server_limit: int) -> ModelDbConnectionBudget:
    return ModelDbConnectionBudget(
        server_max_connections=server_limit,
        reserved_connections=3,
        services=(
            ModelDbPoolLimit(
                service="db_handler", max_connections=10, rollout_copies=2
            ),
            ModelDbPoolLimit(service="state_io", max_connections=5, rollout_copies=2),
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


_STATE_IO = {
    "database": "omnibase_infra",
    "table": "delegation_workflow_state",
    "key": "correlation_id",
    "codec": {"module": "tests", "name": "codec"},
}


def _state_io_pool_factory(monkeypatch: pytest.MonkeyPatch) -> Callable[[], object]:
    """The pool factory auto-wiring hands the state store of a state_io contract."""
    monkeypatch.setenv("OMNIBASE_INFRA_DB_URL", "postgresql://u@localhost:5432/db")
    monkeypatch.setattr(handler_wiring, "_import_handler_class", lambda *_: MagicMock)
    adapter = MagicMock()
    monkeypatch.setattr(handler_wiring, "StateStoreAdapter", adapter)
    handler_wiring._make_stateful_dispatch_callback(MagicMock(), None, _STATE_IO)
    return adapter.call_args.kwargs["pool_factory"]


@pytest.mark.asyncio
async def test_state_io_wiring_opens_its_pool_at_the_stored_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stored(monkeypatch, {"state_io": {"max_connections": 3}})
    factory = _state_io_pool_factory(monkeypatch)
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        await factory()
    assert create.call_args.kwargs["max_size"] == 3
    assert create.call_args.kwargs["database"] == "db"


@pytest.mark.asyncio
async def test_state_io_wiring_refuses_by_key_name_and_opens_no_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stored(monkeypatch, {})
    factory = _state_io_pool_factory(monkeypatch)
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        with pytest.raises(
            ProtocolConfigurationError,
            match=rf"{_OVERLAY}\.state_io\.max_connections",
        ):
            await factory()
    create.assert_not_called()


def _materializer(
    monkeypatch: pytest.MonkeyPatch, configured: bool
) -> DependencyMaterializer:
    """One with a given pool config, or one that reads it from the environment."""
    monkeypatch.setenv("OMNIBASE_INFRA_DB_URL", "postgresql://u@localhost:5432/db")
    if not configured:
        return DependencyMaterializer()
    pool = ModelPostgresPoolConfig(database="d", host="h", min_size=2, max_size=10)
    return DependencyMaterializer(ModelMaterializerConfig(postgres=pool))


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [True, False], ids=["config", "environment"])
async def test_contract_dependency_resource_opens_at_the_stored_limit(
    monkeypatch: pytest.MonkeyPatch, configured: bool
) -> None:
    _stored(monkeypatch, {"contract_dependency": {"max_connections": 3}})
    materializer = _materializer(monkeypatch, configured)
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        await materializer._create_resource("postgres_pool", uuid4())
    assert create.call_args.kwargs["max_size"] == 3


@pytest.mark.asyncio
async def test_contract_dependency_resource_refuses_and_opens_no_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stored(monkeypatch, {})
    materializer = _materializer(monkeypatch, True)
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        with pytest.raises(
            ProtocolConfigurationError,
            match=rf"{_OVERLAY}\.contract_dependency\.max_connections",
        ):
            await materializer._create_resource("postgres_pool", uuid4())
    create.assert_not_called()


@pytest.mark.asyncio
async def test_contract_dependency_config_takes_the_stored_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stored(monkeypatch, {"contract_dependency": {"max_connections": 1}})
    config = await ModelDbConnectionLimit.contract_dependency(
        ModelPostgresPoolConfig(database="d", host="h", min_size=2, max_size=10)
    )
    assert (config.min_size, config.max_size) == (1, 1)
