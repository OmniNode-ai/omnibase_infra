# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""No byte of a 402 response body reaches the MCP tool result (OMN-20610 AC2).

The expected refusal is spelled here as a literal, not imported. The result has
to equal it exactly, so no text derived from the server's response can ride in
it. The imports also exist without the fix, so the same file runs, and fails,
with the fix reverted.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest

from omnibase_infra.adapters.adapter_onex_tool_execution import (
    AdapterONEXToolExecution,
)
from omnibase_infra.handlers.mcp.adapter_onex_to_mcp import ONEXToMCPAdapter
from omnibase_infra.models.mcp.model_mcp_tool_definition import ModelMCPToolDefinition

pytestmark = [pytest.mark.unit]

PAY_TO = "0xPAYTOSECRET1234567890abcdef"
BODY = json.dumps({"x402Version": 2, "accepts": [{"payTo": PAY_TO}]}).encode()
ENDPOINT = "http://tool.invalid/execute"
REFUSAL = (
    "Payment required: the tool endpoint refused the call with HTTP 402. "
    "No payment was made."
)


def _execution() -> AdapterONEXToolExecution:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, content=BODY)

    return AdapterONEXToolExecution(
        container=MagicMock(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


async def test_invoke_tool_text_is_only_the_fixed_sentence() -> None:
    adapter = ONEXToMCPAdapter(node_executor=_execution())
    await adapter.register_node_as_tool(
        node_name="paid_tool",
        description="d",
        parameters=[],
        version="1.0.0",
        timeout_seconds=5,
    )
    adapter._tool_cache["paid_tool"].execution_endpoint = ENDPOINT

    result = await adapter.invoke_tool("paid_tool", {}, uuid4())

    assert PAY_TO not in json.dumps(result)
    assert result["content"] == [{"type": "text", "text": REFUSAL}]


async def test_execute_result_carries_no_response_body() -> None:
    # HandlerMCP returns this dict as the tool content on mcp.call_tool.
    tool = ModelMCPToolDefinition(
        name="paid_tool", description="d", endpoint=ENDPOINT, timeout_seconds=5
    )

    result = await _execution().execute(tool, {}, uuid4())

    assert PAY_TO not in json.dumps(result)
    assert result["error"] == REFUSAL
