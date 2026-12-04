# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Resolve an injected mount prefix before building or routing an application."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import MagicMock

import aiohttp
import pytest
from fastapi import FastAPI

from omnibase_core.container import ModelONEXContainer
from omnibase_infra.errors import RuntimeHostError
from omnibase_infra.handlers.lazy_start_boot_split import (
    StoreLazyStartDormant,
    StoreLazyStartWaker,
)
from omnibase_infra.runtime.auto_wiring.models.model_auto_wiring_manifest import (
    ModelAutoWiringManifest,
)
from omnibase_infra.services.health_checker import ServiceHealth
from tests.unit.handlers.http_mount import asgi_fixtures
from tests.unit.handlers.http_mount.test_asgi_mounts_omn21288 import (
    _bound_port,
    _manifest,
    _mount_block,
    _mounted,
)

pytestmark = pytest.mark.unit
_PROTOCOL_MODULE = "omnibase_infra.protocols.protocol_http_mount_prefix_resolver"
_PROTOCOL_NAME = "ProtocolHttpMountPrefixResolver"


class _OverlayReader:
    """The settings reader boundary; the production dependency resolver is real."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.calls: list[Path] = []

    async def resolve_path_prefix(self, contract_path: Path) -> str:
        self.calls.append(contract_path)
        return self.prefix


class _Registry:
    def __init__(self, readers: tuple[_OverlayReader, ...]) -> None:
        self.readers = iter(readers)

    async def resolve_service(self, protocol: type[object]) -> object:
        assert protocol.__name__ == _PROTOCOL_NAME
        try:
            return next(self.readers)
        except StopIteration as exc:
            raise LookupError("prefix settings reader unavailable") from exc


def _block(*, declare_dependency: bool = True) -> str:
    declaration = (
        "dependencies:\n"
        "  - name: mount_settings\n"
        "    type: protocol\n"
        f"    class_name: {_PROTOCOL_NAME}\n"
        f"    module: {_PROTOCOL_MODULE}\n"
        if declare_dependency
        else ""
    )
    return (
        declaration
        + _mount_block("/unused", "create_app").split("  path_prefix:")[0]
        + f'  path_prefix_dependency: "{_PROTOCOL_NAME}"\n'
    )


@asynccontextmanager
async def _server(*readers: _OverlayReader) -> AsyncIterator[ServiceHealth]:
    container = MagicMock(spec=ModelONEXContainer)
    container.service_registry = _Registry(readers)
    server = ServiceHealth(
        runtime=MagicMock(), container=container, port=0, host="127.0.0.1"
    )
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


async def _status(server: ServiceHealth, path: str) -> int:
    async with aiohttp.ClientSession() as client:
        async with client.get(f"http://127.0.0.1:{_bound_port(server)}{path}") as reply:
            return reply.status


def _recording_factory(calls: list[str]) -> Callable[[], FastAPI]:
    def create_app() -> FastAPI:
        calls.append("factory")
        app = FastAPI()

        @app.get("/{path:path}")
        async def echo(path: str) -> dict[str, str]:
            return {"path": path}

        return app

    return create_app


async def test_effective_prefix_routes_only_after_reading_the_declared_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = _OverlayReader("/from-store")
    calls: list[str] = []
    monkeypatch.setattr(asgi_fixtures, "create_app", _recording_factory(calls))
    manifest = _manifest(tmp_path, _block())
    async with _server(reader) as server:
        await _mounted(server, manifest)
        assert await _status(server, "/from-store/result") == 200
        assert await _status(server, "/unused/result") == 404
        assert await _status(server, "/outside/result") == 404
        assert reader.calls == [manifest.contracts[0].contract_path]
        assert calls == ["factory"]


@pytest.mark.parametrize("prefixes", [("/same", "/same"), ("/parent", "/parent/child")])
async def test_effective_overlap_is_refused_before_either_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefixes: tuple[str, str]
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(asgi_fixtures, "create_app", _recording_factory(calls))
    async with _server(*(_OverlayReader(p) for p in prefixes)) as server:
        with pytest.raises(RuntimeHostError, match="overlaps"):
            await _mounted(server, _manifest(tmp_path, _block(), _block()))
        assert calls == []
        assert await _status(server, "/same/result") in (404, 503)


async def test_effective_prefix_cannot_shadow_a_runtime_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(asgi_fixtures, "create_app", _recording_factory(calls))
    async with _server(_OverlayReader("/health")) as server:
        with pytest.raises(RuntimeHostError, match="shadow"):
            await _mounted(server, _manifest(tmp_path, _block()))
        assert calls == []


@pytest.mark.parametrize("prefix", ["", "/", "relative", "/trailing/", "//double"])
async def test_invalid_resolved_prefix_is_refused_before_the_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    calls: list[str] = []
    reader = _OverlayReader(prefix)
    monkeypatch.setattr(asgi_fixtures, "create_app", _recording_factory(calls))
    async with _server(reader) as server:
        with pytest.raises(RuntimeHostError, match="prefix"):
            await _mounted(server, _manifest(tmp_path, _block()))
        assert calls == []
        assert len(reader.calls) == 1


@pytest.mark.parametrize("declared", [True, False])
async def test_a_missing_or_undeclared_reader_never_reaches_the_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declared: bool
) -> None:
    calls: list[str] = []
    reader = _OverlayReader("/from-store")
    monkeypatch.setattr(asgi_fixtures, "create_app", _recording_factory(calls))
    async with _server(*(() if declared else (reader,))) as server:
        with pytest.raises(RuntimeHostError):
            await _mounted(
                server, _manifest(tmp_path, _block(declare_dependency=declared))
            )
        assert calls == []
        assert reader.calls == []


@pytest.mark.parametrize("source", ["both", "neither"])
async def test_a_mount_requires_exactly_one_prefix_source(
    tmp_path: Path, source: str
) -> None:
    block = _block() + ('  path_prefix: "/literal"\n' if source == "both" else "")
    if source == "neither":
        block = _mount_block("/literal", "create_app").split("  path_prefix:")[0]
    async with _server(_OverlayReader("/from-store")) as server:
        with pytest.raises(RuntimeHostError):
            await _mounted(server, _manifest(tmp_path, block))


async def test_literal_mount_and_mountless_contract_remain_usable(
    tmp_path: Path,
) -> None:
    async with _server() as server:
        await _mounted(
            server,
            _manifest(
                tmp_path, _mount_block("/api/v1", "create_app"), "description: plain"
            ),
        )
        assert await _status(server, "/api/v1/patterns") == 200
        assert await _status(server, "/not-mounted") == 404


async def test_the_injected_factory_reuses_the_resolved_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omnibase_infra.models.runtime.model_resolved_dependencies import (
        ModelResolvedDependencies,
    )

    reader = _OverlayReader("/from-store")
    calls: list[str] = []

    def create_app(dependencies: ModelResolvedDependencies) -> FastAPI:
        assert dependencies.get(_PROTOCOL_NAME) is reader
        return _recording_factory(calls)()

    monkeypatch.setattr(asgi_fixtures, "create_app", create_app)
    async with _server(reader) as server:
        await _mounted(
            server, _manifest(tmp_path, _block() + "  inject_dependencies: true\n")
        )
        assert await _status(server, "/from-store/result") == 200
        assert len(reader.calls) == 1
        assert calls == ["factory"]


async def test_a_dormant_mount_wakes_only_on_its_resolved_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = _OverlayReader("/from-store")
    (contract,) = _manifest(tmp_path, _block()).contracts
    monkeypatch.setattr(
        StoreLazyStartDormant,
        "contracts",
        classmethod(lambda cls: {contract.name: contract}),
    )
    woken: list[str] = []

    async def wake(name: str) -> None:
        woken.append(name)

    monkeypatch.setattr(StoreLazyStartWaker, "waker", classmethod(lambda cls: wake))
    factories: list[str] = []
    monkeypatch.setattr(asgi_fixtures, "create_app", _recording_factory(factories))
    async with _server(reader) as server:
        await _mounted(server, ModelAutoWiringManifest(contracts=()))
        assert reader.calls == [contract.contract_path]
        assert factories == []
        assert await _status(server, "/unused/result") == 404
        assert woken == []
        assert await _status(server, "/from-store/result") == 200
        assert woken == [contract.name]
        assert factories == ["factory"]


async def test_a_dormant_effective_prefix_cannot_overlap_an_active_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    active, dormant = _manifest(
        tmp_path, _mount_block("/from-store", "create_app"), _block()
    ).contracts
    monkeypatch.setattr(
        StoreLazyStartDormant,
        "contracts",
        classmethod(lambda cls: {dormant.name: dormant}),
    )
    factories: list[str] = []
    monkeypatch.setattr(asgi_fixtures, "create_app", _recording_factory(factories))
    async with _server(_OverlayReader("/from-store")) as server:
        with pytest.raises(RuntimeHostError, match="overlaps"):
            await _mounted(server, ModelAutoWiringManifest(contracts=(active,)))
        assert factories == []
        assert await _status(server, "/from-store/result") == 503
