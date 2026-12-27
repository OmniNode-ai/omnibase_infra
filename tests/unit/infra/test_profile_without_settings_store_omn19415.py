# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A profile that states it has no settings store opens its pools (OMN-19415 AC8).

Its pools carry no limit of ours, so the database driver's own default holds, and one
log line per process says so. A runtime that states nothing, states it wrongly or
also names a store refuses by key name.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Awaitable, Callable, Iterator, Mapping
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import asyncpg
import pytest
import yaml

from omnibase_infra.docker.catalog.enum_infra_layer import EnumInfraLayer
from omnibase_infra.docker.catalog.generator import generate_compose
from omnibase_infra.docker.catalog.resolver import CatalogResolver
from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.handlers.handler_db import HandlerDb
from omnibase_infra.models import model_db_connection_limit as limits
from omnibase_infra.models.model_db_connection_limit import ModelDbConnectionLimit
from omnibase_infra.runtime.dependency_materializer import DependencyMaterializer
from omnibase_infra.runtime.models.model_materializer_config import (
    ModelMaterializerConfig,
)
from omnibase_infra.runtime.models.model_postgres_pool_config import (
    ModelPostgresPoolConfig,
)
from tests.helpers.lane_overlay_fixtures import load_compose

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[3]
_ABSENT = "ONEX_SETTINGS_STORE_ABSENT"
_KIND = "ONEX_SETTINGS_STORE_KIND"
_KEY = r"runtime_database_connection_limits\.db_handler\.max_connections"
_REASON = "reason=profile_declares_no_settings_store"
_DSN = "postgresql://u@h:5432/d"
# The driver's own maximum, read from the driver: no number is stated here either.
_DRIVER = inspect.signature(asyncpg.create_pool).parameters["max_size"].default
# The real opener, taken before the suite fixture replaces it.
_OPEN_STORE = limits._open_store


@pytest.fixture(autouse=True)
def _real_store_opener(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(limits, "_open_store", _OPEN_STORE)
    limits._log_driver_default.cache_clear()
    yield
    limits._log_driver_default.cache_clear()


@pytest.fixture
def stated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_ABSENT, "true")


@pytest.mark.asyncio
async def test_db_handler_opens_at_the_driver_default_and_reports_it(
    stated: None,
) -> None:
    handler = HandlerDb(MagicMock())
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        await handler.initialize({"dsn": _DSN})
    assert create.call_args.kwargs["max_size"] == _DRIVER
    assert create.call_args.kwargs["min_size"] == 1
    assert handler.describe().pool_size == _DRIVER


@pytest.mark.asyncio
async def test_the_limit_follows_the_driver_and_is_no_number_of_ours(
    stated: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def create_pool(dsn: str, *, max_size: int = 4) -> None: ...

    monkeypatch.setattr("asyncpg.pool.create_pool", create_pool)
    assert (await ModelDbConnectionLimit.read("db_handler")).max_connections == 4


def _open_by_name(service: str) -> Callable[[], Awaitable[object]]:
    return lambda: ModelDbConnectionLimit.open_pool(service, _DSN)


_BY_NAME = (
    "baselines_compute",
    "savings_correlation",
    "dlq_plugin",
    "context_audit_consumer",
    "skill_lifecycle_consumer",
    "infra_routing_decisions_consumer",
)


async def _open_state_io() -> None:
    config = ModelPostgresPoolConfig(database="d", host="h")
    await ModelDbConnectionLimit.state_io_factory(config)()


async def _open_configured_dependency() -> None:
    config = ModelPostgresPoolConfig(database="d", host="h", min_size=1, max_size=3)
    materializer = DependencyMaterializer(ModelMaterializerConfig(postgres=config))
    await materializer._create_resource("postgres_pool", uuid4())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "open_pool",
    [*map(_open_by_name, _BY_NAME), _open_state_io, _open_configured_dependency],
    ids=[*_BY_NAME, "state_io", "contract_dependency"],
)
async def test_provider_pool_opens_without_a_limit_of_ours(
    stated: None, open_pool: Callable[[], Awaitable[object]]
) -> None:
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        await open_pool()
    assert create.call_args.kwargs["max_size"] == _DRIVER
    assert create.call_args.kwargs["min_size"] == 1
    assert create.call_args.kwargs["host"] == "h"


@pytest.mark.asyncio
async def test_the_environment_pool_size_is_no_limit_either(
    monkeypatch: pytest.MonkeyPatch, stated: None
) -> None:
    monkeypatch.setenv("OMNIBASE_INFRA_DB_URL", _DSN)
    monkeypatch.setenv("POSTGRES_POOL_MAX_SIZE", "7")
    config = await ModelDbConnectionLimit.contract_dependency(None)
    assert config.max_size == _DRIVER


@pytest.mark.asyncio
async def test_one_log_line_per_process_names_the_reason(
    stated: None, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger=limits.__name__):
        for service in ("db_handler", "state_io", "dlq_plugin"):
            limit = await ModelDbConnectionLimit.read(service)
            assert limit.max_connections == _DRIVER
    lines = [r.getMessage() for r in caplog.records if r.name == limits.__name__]
    assert len(lines) == 1
    assert _REASON in lines[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("environ", "names"),
    [
        ({}, (_KIND, _ABSENT)),
        ({_ABSENT: ""}, (_KIND, _ABSENT)),
        ({_ABSENT: "yes"}, (_ABSENT,)),
        ({_ABSENT: "false"}, (_ABSENT,)),
        ({_ABSENT: "true", _KIND: "store_fake"}, (_ABSENT, _KIND)),
        # A store that is named and cannot be opened is never read as absent.
        ({_KIND: "store_unregistered"}, (_KIND,)),
    ],
)
async def test_every_other_statement_refuses_by_name_and_opens_no_pool(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    environ: Mapping[str, str],
    names: tuple[str, ...],
) -> None:
    for name in (_ABSENT, _KIND):
        monkeypatch.delenv(name, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        with pytest.raises(ProtocolConfigurationError, match=_KEY) as refused:
            await HandlerDb(MagicMock()).initialize({"dsn": _DSN})
    create.assert_not_called()
    assert all(name in str(refused.value) for name in names)
    # The refusal names the overlay of the limits, not that of another setting.
    assert "runtime_consume_concurrency" not in str(refused.value)
    assert _REASON not in caplog.text


@pytest.mark.asyncio
async def test_a_named_store_that_does_not_answer_refuses_and_opens_no_pool(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = MagicMock()
    store.read_current = AsyncMock(side_effect=ConnectionError("unreachable"))
    monkeypatch.setattr(limits, "_open_store", lambda *_: store)
    monkeypatch.setenv(_KIND, "store_fake")
    with patch("asyncpg.create_pool", new_callable=AsyncMock) as create:
        with pytest.raises(
            ProtocolConfigurationError, match=rf"{_KEY} \(ConnectionError\)"
        ):
            await HandlerDb(MagicMock()).initialize({"dsn": _DSN})
    create.assert_not_called()
    assert _REASON not in caplog.text


def _rendered(bundle: str) -> dict[str, Mapping[str, str]]:
    """The environment of each runtime-layer service of a rendered bundle."""
    stack = CatalogResolver(catalog_dir=str(_REPO / "docker/catalog")).resolve([bundle])
    services = generate_compose(stack)["services"]
    assert isinstance(services, dict)
    return {
        name: services[name].get("environment", {})
        for name, manifest in stack.manifests.items()
        if manifest.layer == EnumInfraLayer.RUNTIME
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("bundle", ["local", "local-market", "local-lane-mirror"])
async def test_every_laptop_runtime_states_it_and_reads_no_limit(bundle: str) -> None:
    rendered = _rendered(bundle)
    assert {"omninode-runtime", "runtime-effects"} <= set(rendered)
    for name, environ in rendered.items():
        assert environ.get(_ABSENT) == "true", name
        limit = await ModelDbConnectionLimit.read("db_handler", environ)
        assert limit.max_connections == _DRIVER, name


def test_no_other_bundle_states_it() -> None:
    bundles = yaml.safe_load((_REPO / "docker/catalog/bundles.yaml").read_text())
    stating = {n for n, b in bundles.items() if _ABSENT in (b.get("inject_env") or {})}
    assert stating == {"local"}


def test_no_lane_that_names_a_store_states_it_has_none() -> None:
    naming = {
        f"{path.name}:{name}": env
        for path in sorted((_REPO / "docker").glob("docker-compose.*.yml"))
        for name, service in (load_compose(path).get("services") or {}).items()
        if _KIND in (env := (service or {}).get("environment") or {})
    }
    assert len(naming) >= 6
    assert not [name for name, env in naming.items() if _ABSENT in env]


def test_the_e2e_stack_runs_no_store_and_states_it() -> None:
    e2e = load_compose(_REPO / "docker/docker-compose.e2e.yml")["services"]["runtime"]
    assert e2e["environment"][_ABSENT] == "true"
