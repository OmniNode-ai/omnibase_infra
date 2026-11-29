# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Bind an admitted MCP registry entry to its typed request-response bus route."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
from uuid import uuid4

from mcp import types as mcp_types
from pydantic import BaseModel, ValidationError

from omnibase_core.models.contracts.subcontracts import (
    ModelReplyTopics,
    ModelRequestResponseConfig,
    ModelRequestResponseInstance,
)
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.errors import InfraTimeoutError

if TYPE_CHECKING:
    from omnibase_core.models.contracts.model_contract_mcp_config import (
        ModelContractMcpTool,
    )
    from omnibase_infra.models.mcp.model_mcp_principal import ModelMcpPrincipal
    from omnibase_infra.runtime.request_response_wiring import RequestResponseWiring

_CONTEXT_FIELDS = frozenset({"agent_id", "correlation_id", "tenant_id"})


def _model_class(path: str) -> type[BaseModel]:
    module, _, name = path.rpartition(".")
    value = getattr(import_module(module), name)
    if not isinstance(value, type) or not issubclass(value, BaseModel):
        raise TypeError(f"MCP entry model {path!r} must be a Pydantic model")
    return value


def _invalid_arguments() -> mcp_types.CallToolResult:
    return mcp_types.CallToolResult(
        is_error=True,
        content=[mcp_types.TextContent(type="text", text="Invalid MCP tool arguments")],
    )


class AdapterMcpToolBusDispatch:
    """One tool's command and terminal topics, as declared by the owning node.

    The server node admits the route in the live registry before calling
    ``start``. It publishes the definition only once startup completes, applies
    the caller's grant on calls, and withdraws the definition before ``stop``.
    """

    def __init__(
        self,
        *,
        wiring: RequestResponseWiring,
        entry: ModelContractMcpTool,
        source_tool: str,
    ) -> None:
        self._wiring = wiring
        self._entry = entry
        self._source_tool = source_tool
        self._input_model = _model_class(entry.input_model)
        self._output_model = _model_class(entry.output_model)

    @property
    def name(self) -> str:
        return self._entry.tool_name

    async def start(self) -> None:
        await self._wiring.wire_request_response(
            ModelRequestResponseConfig(
                instances=[
                    ModelRequestResponseInstance(
                        name=self.name,
                        request_topic=self._entry.command_topic,
                        reply_topics=ModelReplyTopics(
                            completed=self._entry.completed_topic,
                            failed=self._entry.failed_topic,
                        ),
                        timeout_seconds=self._entry.timeout_seconds,
                    )
                ]
            )
        )

    async def stop(self) -> None:
        await self._wiring.unwire_request_response(self.name)

    def definition(self) -> mcp_types.Tool:
        schema = self._input_model.model_json_schema(by_alias=False)
        for field in _CONTEXT_FIELDS:
            schema.get("properties", {}).pop(field, None)
        if "required" in schema:
            schema["required"] = [
                name for name in schema["required"] if name not in _CONTEXT_FIELDS
            ]
        return mcp_types.Tool(
            name=self.name,
            description=self._entry.description,
            input_schema=schema,
            output_schema=self._output_model.model_json_schema(),
        )

    async def call(
        self, principal: ModelMcpPrincipal, arguments: dict[str, object]
    ) -> mcp_types.CallToolResult:
        """Validate caller input and send the command under a server-owned identity."""
        if _CONTEXT_FIELDS.intersection(arguments):
            return _invalid_arguments()
        correlation_id = uuid4()
        request_context = {
            "agent_id": str(principal.agent_id),
            "tenant_id": str(principal.tenant_id),
            "correlation_id": correlation_id,
        }
        payload = dict(arguments)
        payload.update(
            (name, value)
            for name, value in request_context.items()
            if name in self._input_model.model_fields
        )
        try:
            command = self._input_model.model_validate(
                payload, by_alias=False, by_name=True
            )
        except ValidationError:
            return _invalid_arguments()

        try:
            result = await self._wiring.send_enveloped_request(
                self.name,
                ModelEventEnvelope(
                    payload=command,
                    tenant_id=str(principal.tenant_id),
                    correlation_id=correlation_id,
                    source_tool=self._source_tool,
                ),
                self._output_model,
            )
        except InfraTimeoutError:
            return mcp_types.CallToolResult(
                is_error=True,
                content=[mcp_types.TextContent(type="text", text="MCP tool timed out")],
            )
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text=result.model_dump_json())],
            structured_content=result.model_dump(mode="json"),
        )
