# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""No byte of a 402 response body reaches the MCP tool result (OMN-20610 AC2).

The expected refusal is spelled here as a literal, not imported. Each whole
result has to equal its expected value, so no key and no text derived from the
server's response can ride in it, whole or in part or re-encoded. A body that is
not JSON is held to the same value. The imports also exist without the fix, so
the same file runs, and fails, with the fix reverted.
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
BODIES = [
    pytest.param(
        json.dumps({"x402Version": 2, "accepts": [{"payTo": PAY_TO}]}).encode(),
        id="json",
    ),
    pytest.param(f"pay {PAY_TO} to continue".encode(), id="not-json"),
]
ENDPOINT = "http://tool.invalid/execute"
REFUSAL = (
    "Payment required: the tool endpoint refused the call with HTTP 402. "
    "No payment was made."
)


def _execution(body: bytes) -> AdapterONEXToolExecution:
    # The JSON body is answered as a real 402 is: with its content type and a
    # payment-required header, so neither can switch the body into the result.
    headers = (
        {"content-type": "application/json", "payment-required": "x402-offer"}
        if body.startswith(b"{")
        else {}
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, content=body, headers=headers)

    return AdapterONEXToolExecution(
        container=MagicMock(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


@pytest.mark.parametrize("body", BODIES)
async def test_invoke_tool_result_is_only_the_fixed_refusal(body: bytes) -> None:
    adapter = ONEXToMCPAdapter(node_executor=_execution(body))
    await adapter.register_node_as_tool(
        node_name="paid_tool",
        description="d",
        parameters=[],
        version="1.0.0",
        timeout_seconds=5,
    )
    adapter._tool_cache["paid_tool"].execution_endpoint = ENDPOINT

    result = await adapter.invoke_tool("paid_tool", {}, uuid4())

    assert result == {
        "content": [{"type": "text", "text": REFUSAL}],
        "isError": True,
    }


@pytest.mark.parametrize("body", BODIES)
async def test_execute_result_carries_no_response_body(body: bytes) -> None:
    # HandlerMCP returns this dict as the tool content on mcp.call_tool.
    tool = ModelMCPToolDefinition(
        name="paid_tool", description="d", endpoint=ENDPOINT, timeout_seconds=5
    )

    result = await _execution(body).execute(tool, {}, uuid4())

    assert result == {"success": False, "error": REFUSAL, "payment_refused": True}
