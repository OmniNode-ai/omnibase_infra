# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Drive the SDK through the same HTTP mount and listener the kernel uses."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from sys import modules
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import aiohttp
import pytest
from mcp import types as mcp_types
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, ConfigDict
from starlette.datastructures import Headers

from omnibase_core.models.contracts.model_contract_mcp_config import (
    ModelContractMcpTool,
)
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.handlers.mcp.transport_streamable_http import (
    TransportMCPStreamableHttp,
)
from omnibase_infra.handlers.models.mcp import ModelMcpHandlerConfig
from omnibase_infra.protocols import ProtocolEventBusLike
from omnibase_infra.runtime.request_response_wiring import RequestResponseWiring
from tests.unit.handlers.http_mount.test_asgi_mounts_omn21288 import (
    _bound_port,
    _manifest,
    _mounted,
    _server,
)

if TYPE_CHECKING:
    from starlette.types import ASGIApp

    from omnibase_infra.models.mcp.model_mcp_principal import ModelMcpPrincipal
    from omnibase_infra.models.runtime.model_resolved_dependencies import (
        ModelResolvedDependencies,
    )

pytestmark = pytest.mark.unit

_MOUNT_PATH = "/mcp"
_PROTOCOL = "2025-11-25"
_ACCEPT = "application/json, text/event-stream"


def create_static_mcp_app() -> ASGIApp:
    transport = TransportMCPStreamableHttp(
        ModelMcpHandlerConfig(path=_MOUNT_PATH, auth_enabled=False, stateless=False)
    )
    return transport.create_app(tools=[], tool_executor=lambda name, args: None)


@asynccontextmanager
async def _client(tmp_path: Path, factory: str) -> AsyncIterator[aiohttp.ClientSession]:
    server = await _server()
    try:
        block = f'http_mount:\n  factory: "{__name__}:{factory}"\n  path_prefix: "{_MOUNT_PATH}"'
        await _mounted(server, _manifest(tmp_path, block))
        async with aiohttp.ClientSession(
            base_url=f"http://127.0.0.1:{_bound_port(server)}",
            headers={"Accept": _ACCEPT},
        ) as client:
            yield client
    finally:
        await server.stop()


async def _serve_mcp_mount_probe(port_file: Path) -> None:
    """Serve the runtime listener for the hosted loopback initialize probe."""
    server = await _server()
    try:
        block = (
            f'http_mount:\n  factory: "{__name__}:create_static_mcp_app"\n'
            f'  path_prefix: "{_MOUNT_PATH}"'
        )
        await _mounted(server, _manifest(port_file.parent, block))
        logging.getLogger("mcp.server.streamable_http_manager").setLevel(
            logging.WARNING
        )
        port_file.write_text(str(_bound_port(server)), encoding="utf-8")
        await asyncio.Event().wait()
    finally:
        await server.stop()


async def _initialize(
    client: aiohttp.ClientSession, headers: dict[str, str] | None = None
) -> dict[str, str]:
    async with client.post(
        _MOUNT_PATH,
        json={
            "jsonrpc": "2.0",
            "method": "initialize",
            "id": 1,
            "params": {
                "protocolVersion": _PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": "runtime-test", "version": "1"},
            },
        },
        headers=headers,
        allow_redirects=False,
    ) as response:
        assert response.status == 200
        assert (await response.json())["result"]["protocolVersion"] == _PROTOCOL
        return {
            "Mcp-Session-Id": response.headers["Mcp-Session-Id"],
            "Mcp-Protocol-Version": _PROTOCOL,
        }


async def test_sdk_lifespan_serves_initialize_at_declared_path(tmp_path: Path) -> None:
    async with _client(tmp_path, "create_static_mcp_app") as client:
        headers = await _initialize(client)
        async with client.post(
            _MOUNT_PATH,
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers=headers,
        ) as response:
            assert response.status == 202
        async with client.post(
            _MOUNT_PATH,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            headers=headers,
        ) as response:
            assert response.status == 200
            assert (await response.json())["result"]["tools"] == []


class FixtureCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str
    correlation_id: UUID
    tenant_id: str


class FixtureTerminal(BaseModel):
    answer: str


@pytest.fixture
async def live_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[dict[str, str], dict[str, str], set[str], list[str]]]:
    """Bind a registry entry to a typed route and a planted broker response."""
    from omnibase_infra.handlers.mcp.adapter_mcp_tool_bus_dispatch import (
        AdapterMcpToolBusDispatch,
    )
    from omnibase_infra.models.mcp.model_mcp_principal import ModelMcpPrincipal

    agent_id = uuid4()
    tenant_id = uuid4()
    principals = {
        name: ModelMcpPrincipal(
            credential_id=uuid4(), tenant_id=tenant_id, agent_id=agent_id
        )
        for name in ("fixture-a", "fixture-b")
    }
    entry = ModelContractMcpTool(
        tool_name="eligible_task",
        description="Run an eligible fixture task",
        input_model=f"{__name__}.FixtureCommand",
        output_model=f"{__name__}.FixtureTerminal",
        command_topic="onex.cmd.fixture.mcp-request.v1",
        completed_topic="onex.evt.fixture.mcp-completed.v1",
        failed_topic="onex.evt.fixture.mcp-failed.v1",
        timeout_seconds=2,
    )
    visible = {entry.tool_name}
    dispatched: list[str] = []
    bus = MagicMock(spec=ProtocolEventBusLike)
    wiring = RequestResponseWiring(
        bus, "test", "mcp-fixture", bootstrap_servers="localhost:9092"
    )
    consumer = MagicMock(start=AsyncMock(), stop=AsyncMock())
    monkeypatch.setattr(
        "omnibase_infra.runtime.request_response_wiring.AIOKafkaConsumer",
        MagicMock(return_value=consumer),
    )
    route = AdapterMcpToolBusDispatch(
        wiring=wiring, entry=entry, source_tool="fixture-mcp"
    )

    async def publish(topic: str, key: bytes, value: bytes) -> None:
        assert topic == entry.command_topic
        command = ModelEventEnvelope[FixtureCommand].model_validate_json(value)
        assert command.payload.prompt == "fixture task"
        assert command.tenant_id == command.payload.tenant_id == str(tenant_id)
        assert command.correlation_id == command.payload.correlation_id
        assert key == str(command.correlation_id).encode()
        dispatched.append(topic)
        reply = ModelEventEnvelope[FixtureTerminal](
            payload=FixtureTerminal(answer="terminal"),
            tenant_id=command.tenant_id,
            correlation_id=command.correlation_id,
        )
        await wiring._handle_response_message(
            wiring._instances[entry.tool_name],
            MagicMock(
                topic=entry.completed_topic, value=reply.model_dump_json().encode()
            ),
        )

    bus.publish = AsyncMock(side_effect=publish)

    async def authenticate(headers: Headers) -> ModelMcpPrincipal | None:
        return principals.get(headers.get("authorization", "").removeprefix("Bearer "))

    async def list_tools(
        principal: ModelMcpPrincipal,
    ) -> list[AdapterMcpToolBusDispatch]:
        assert principal.agent_id == agent_id
        return [route] if entry.tool_name in visible else []

    async def call_tool(
        principal: ModelMcpPrincipal,
        selected: AdapterMcpToolBusDispatch,
        arguments: dict[str, object],
    ) -> mcp_types.CallToolResult:
        assert principal == principals["fixture-a"]
        assert selected.name in visible
        return await selected.call(principal, arguments)

    def create_app() -> ASGIApp:
        return TransportMCPStreamableHttp.create_mounted_app(
            path=_MOUNT_PATH,
            authenticate=authenticate,
            list_tools=list_tools,
            call_tool=call_tool,
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=["127.0.0.1:*"],
                allowed_origins=[],
            ),
        )

    monkeypatch.setattr(modules[__name__], "create_app", create_app, raising=False)
    agent_headers = {"X-Onex-Agent-Id": str(agent_id)}
    await route.start()
    try:
        yield (
            {**agent_headers, "Authorization": "Bearer fixture-a"},
            {**agent_headers, "Authorization": "Bearer fixture-b"},
            visible,
            dispatched,
        )
    finally:
        await route.stop()


async def test_sdk_runs_live_hooks_and_binds_session_to_grant(
    tmp_path: Path,
    live_tools: tuple[dict[str, str], dict[str, str], set[str], list[str]],
) -> None:
    credential_a, credential_b, visible, dispatched = live_tools
    async with _client(tmp_path, "create_app") as client:
        headers = {**credential_a, **(await _initialize(client, credential_a))}
        async with client.post(
            _MOUNT_PATH,
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers=headers,
        ) as response:
            assert response.status == 202

        listed = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        async with client.post(_MOUNT_PATH, json=listed, headers=headers) as response:
            assert response.status == 200
            tools = (await response.json())["result"]["tools"]
            assert [tool["name"] for tool in tools] == ["eligible_task"]
            assert set(tools[0]["inputSchema"]["properties"]) == {"prompt"}
            assert tools[0]["inputSchema"]["required"] == ["prompt"]

        call = {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "eligible_task",
                "arguments": {"prompt": "fixture task"},
            },
        }
        async with client.post(
            _MOUNT_PATH, json=call, headers={**headers, **credential_b}
        ) as response:
            assert response.status == 404
        async with client.post(
            _MOUNT_PATH, json=call, headers={**headers, "X-Onex-Agent-Id": str(uuid4())}
        ) as response:
            assert response.status == 401
        async with client.post(
            _MOUNT_PATH,
            json=call,
            headers={**headers, "Origin": "https://untrusted.invalid"},
        ) as response:
            assert response.status == 403
        bad = {
            **call,
            "params": {
                "name": "eligible_task",
                "arguments": {"prompt": "fixture task", "tenant_id": "lab-b"},
            },
        }
        async with client.post(_MOUNT_PATH, json=bad, headers=headers) as response:
            assert (await response.json())["result"]["isError"] is True
        assert dispatched == []

        async with client.post(_MOUNT_PATH, json=call, headers=headers) as response:
            assert response.status == 200
            assert (await response.json())["result"]["structuredContent"] == {
                "answer": "terminal"
            }
        assert dispatched == ["onex.cmd.fixture.mcp-request.v1"]

        visible.clear()
        async with client.post(_MOUNT_PATH, json=listed, headers=headers) as response:
            assert (await response.json())["result"]["tools"] == []
        async with client.post(_MOUNT_PATH, json=call, headers=headers) as response:
            assert (await response.json())["result"]["isError"] is True
        assert dispatched == ["onex.cmd.fixture.mcp-request.v1"]


class MountSettings:
    def __init__(self, path: str) -> None:
        self.path = path


def create_injected_mcp_app(dependencies: ModelResolvedDependencies) -> ASGIApp:
    settings = dependencies.get("MountSettings")
    assert isinstance(settings, MountSettings)
    transport = TransportMCPStreamableHttp(
        ModelMcpHandlerConfig(path=settings.path, auth_enabled=False, stateless=False)
    )
    return transport.create_app(tools=[], tool_executor=lambda name, args: None)


@pytest.mark.parametrize("registered", [True, False])
async def test_http_mount_resolves_declared_factory_dependencies(
    tmp_path: Path, registered: bool
) -> None:
    from omnibase_core.container import ModelONEXContainer
    from omnibase_infra.errors import RuntimeHostError
    from omnibase_infra.services.health_checker import ServiceHealth

    container = ModelONEXContainer()
    if registered:
        assert container.service_registry is not None
        await container.service_registry.register_instance(
            MountSettings, MountSettings(_MOUNT_PATH)
        )
    block = f"""http_mount:
  factory: "{__name__}:create_injected_mcp_app"
  path_prefix: "{_MOUNT_PATH}"
  inject_dependencies: true
dependencies:
  - name: settings
    type: protocol
    class_name: MountSettings
    module: {__name__}
"""
    server = ServiceHealth(
        container=container, runtime=MagicMock(), port=0, host="127.0.0.1"
    )
    await server.start()
    try:
        manifest = _manifest(tmp_path, block)
        if not registered:
            with pytest.raises(RuntimeHostError, match="MountSettings"):
                await _mounted(server, manifest)
            return
        await _mounted(server, manifest)
        async with aiohttp.ClientSession(
            base_url=f"http://127.0.0.1:{_bound_port(server)}",
            headers={"Accept": _ACCEPT},
        ) as client:
            await _initialize(client)
    finally:
        await server.stop()
