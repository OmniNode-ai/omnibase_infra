# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime host takes its plugin loader, pool factory and startup handler by injection.

OMN-28534 AC6. Every case carries ``builds_no_handler``, the name the criterion's
check selects: the host builds none of the three itself, refuses a start that lacks
one, uses each injected part the way the built-in one was used, and the kernel
supplies all three.
"""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

import omnibase_infra.runtime.runtime_host_process as host_module
import omnibase_infra.runtime.service_kernel as kernel_module
from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.handlers.handler_runtime_introspection_startup import (
    HandlerRuntimeIntrospectionStartup,
)
from omnibase_infra.runtime.handler_plugin_loader import HandlerPluginLoader
from omnibase_infra.runtime.handler_pool import HandlerPool
from omnibase_infra.runtime.handler_registry import RegistryProtocolBinding
from omnibase_infra.runtime.runtime_host_process import (
    PluginLoaderContractSource,
    RuntimeHostProcess,
)
from tests.helpers.runtime_helpers import make_runtime_config

pytestmark = pytest.mark.unit

_BUILT_ELSEWHERE = (
    "HandlerPluginLoader",
    "HandlerPool",
    "HandlerRuntimeIntrospectionStartup",
)


class _StubHandler:
    """Minimal handler the registry can hand out."""

    def __init__(self, container: object) -> None:
        self.config: object = None

    async def initialize(self, config: dict[str, object]) -> None:
        self.config = config

    async def shutdown(self) -> None:
        return None

    async def handle(self, envelope: dict[str, object]) -> None:
        return None


def _calls_in(module_path: str) -> list[str]:
    tree = ast.parse(Path(module_path).read_text(encoding="utf-8"))
    return [
        node.func.id if isinstance(node.func, ast.Name) else node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name | ast.Attribute)
    ]


def _host(**kwargs: object) -> RuntimeHostProcess:
    config = make_runtime_config(
        max_concurrent_handlers=kwargs.pop("max_concurrent", 1),
        handler_pool_size=kwargs.pop("pool_size", 1),
    )
    return RuntimeHostProcess(event_bus=EventBusInmemory(), config=config, **kwargs)


def _registry(*handler_types: str) -> RegistryProtocolBinding:
    registry = RegistryProtocolBinding()
    for handler_type in handler_types:
        registry.register(handler_type, _StubHandler)
    return registry


@pytest.mark.parametrize("name", _BUILT_ELSEWHERE)
def test_builds_no_handler_in_the_runtime_host_file(name: str) -> None:
    assert name not in _calls_in(host_module.__file__)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("missing", "kwargs"),
    [
        ("introspection_startup", {}),
        ("handler_pool_factory", {"max_concurrent": 4, "pool_size": 2}),
        ("plugin_loader_factory", {"contract_paths": ["contracts"]}),
    ],
)
async def test_builds_no_handler_default_start_refuses_a_missing_part(
    missing: str, kwargs: dict[str, object]
) -> None:
    parts: dict[str, object] = {
        "introspection_startup": HandlerRuntimeIntrospectionStartup(),
        "handler_pool_factory": HandlerPool,
        "plugin_loader_factory": HandlerPluginLoader,
    }
    del parts[missing]
    bus_start = AsyncMock(spec=EventBusInmemory.start)
    host = _host(**parts, **kwargs)
    host._event_bus.start = bus_start  # type-checked paths are not under test here

    with pytest.raises(ProtocolConfigurationError, match=missing):
        await host.start()

    bus_start.assert_not_awaited()


def test_builds_no_handler_default_contract_source_needs_a_loader_factory() -> None:
    with pytest.raises(TypeError, match="plugin_loader_factory"):
        PluginLoaderContractSource(contract_paths=[])


@pytest.mark.parametrize(
    ("namespaces", "passed"),
    [(None, None), ((), None), (("omnibase_infra.", "x."), ["omnibase_infra.", "x."])],
)
def test_builds_no_handler_plugin_loader_gets_the_allowed_namespaces(
    namespaces: tuple[str, ...] | None, passed: list[str] | None
) -> None:
    factory = MagicMock()

    source = PluginLoaderContractSource(
        contract_paths=[],
        allowed_namespaces=namespaces,
        plugin_loader_factory=factory,
    )

    factory.assert_called_once_with(allowed_namespaces=passed)
    assert source._plugin_loader is factory.return_value


@pytest.mark.asyncio
async def test_builds_no_handler_contract_source_uses_the_injected_factory(
    tmp_path: Path,
) -> None:
    factory = MagicMock()
    factory.return_value.load_from_directory.return_value = []
    host = _host(contract_paths=[str(tmp_path)], plugin_loader_factory=factory)

    await host._resolve_handler_descriptors()

    factory.assert_called_once_with(allowed_namespaces=None)
    factory.return_value.load_from_directory.assert_called_once_with(directory=tmp_path)


@pytest.mark.asyncio
async def test_builds_no_handler_pool_factory_builds_one_pool_per_type() -> None:
    built: list[HandlerPool] = []
    factory = MagicMock(
        side_effect=lambda **kw: built.append(HandlerPool(**kw)) or built[-1]
    )
    host = _host(
        max_concurrent=4,
        pool_size=3,
        handler_pool_factory=factory,
        handler_registry=_registry("alpha", "beta"),
    )

    await host._populate_handlers_from_registry()

    calls = {c.kwargs["handler_type"]: c.kwargs for c in factory.call_args_list}
    assert factory.call_count == 2
    assert sorted(calls) == ["alpha", "beta"]
    assert [c["pool_size"] for c in calls.values()] == [3, 3]
    assert host.handler_pools["alpha"] is not host.handler_pools["beta"]
    assert sorted(host.handler_pools) == ["alpha", "beta"]
    for name, call in calls.items():
        assert host.handler_pools[name].handler_type == name
        assert call["handler_config"] == host._handlers[name].config
        assert call["handler_config"]
        async with host.handler_pools[name].checkout() as pooled:
            assert pooled.config == host._handlers[name].config


@pytest.mark.asyncio
async def test_builds_no_handler_introspection_uses_the_injected_handler() -> None:
    startup = MagicMock(spec=HandlerRuntimeIntrospectionStartup)
    startup.handle = AsyncMock()
    startup.publish_capability_change = AsyncMock()
    startup.heartbeat_readiness.return_value = (True, {"from": "injected"})
    host = _host(introspection_startup=startup)

    await host._publish_introspection_with_jitter(uuid4())
    await host._publish_capability_change("node_a", uuid4())

    startup.handle.assert_awaited_once()
    assert startup.handle.await_args.kwargs["event_bus"] is host._event_bus
    startup.publish_capability_change.assert_awaited_once()
    assert startup.publish_capability_change.await_args.kwargs["node_name"] == "node_a"


@pytest.mark.asyncio
async def test_builds_no_handler_start_boots_through_the_injected_handler() -> None:
    startup = MagicMock(spec=HandlerRuntimeIntrospectionStartup)
    startup.boot = AsyncMock(side_effect=RuntimeError("boot reached"))
    startup.heartbeat_readiness.return_value = (True, {"from": "injected"})
    host = _host(introspection_startup=startup, heartbeat_required=True)

    with pytest.raises(RuntimeError, match="boot reached"):
        await host.start()

    startup.boot.assert_awaited_once_with(host._event_bus, host._introspection_service)
    probes = dict(host._supplemental_readiness_probes)
    assert probes["heartbeat"]() == (True, {"from": "injected"})


def test_builds_no_handler_because_the_kernel_supplies_all_three() -> None:
    tree = ast.parse(Path(kernel_module.__file__).read_text(encoding="utf-8"))
    (call,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "RuntimeHostProcess"
    ]
    supplied = {k.arg: ast.unparse(k.value) for k in call.keywords}

    assert supplied["plugin_loader_factory"] == "HandlerPluginLoader"
    assert supplied["handler_pool_factory"] == "HandlerPool"
    assert supplied["introspection_startup"] == "_Startup()"
