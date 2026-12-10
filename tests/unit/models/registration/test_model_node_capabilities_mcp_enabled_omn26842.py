# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""mcp_enabled on node capabilities equals the contract's mcp.expose (OMN-26842, AC2)."""

from __future__ import annotations

import pytest

from omnibase_core.models.contracts.model_contract_mcp_config import (
    ModelContractMcpConfig,
)
from omnibase_infra.models.registration import ModelNodeCapabilities

pytestmark = pytest.mark.unit


def _topic(kind: str, name: str) -> str:
    return ".".join(("onex", kind, "x", name, "v1"))


_TOOL = {
    "tool_name": "cognee_search",
    "description": "Search",
    "timeout_seconds": 30,
    "input_model": "pkg.models.ModelIn",
    "output_model": "pkg.models.ModelOut",
    "command_topic": _topic("cmd", "search"),
    "completed_topic": _topic("evt", "search-completed"),
    "failed_topic": _topic("evt", "search-failed"),
    "access_class": "write",
}


def test_expose_true_reads_enabled_and_keeps_access_class() -> None:
    caps = ModelNodeCapabilities(mcp={"expose": True, "tools": [_TOOL]})
    assert caps.mcp_enabled is True
    assert caps.mcp is not None
    assert caps.mcp.tools[0].access_class.value == "write"
    assert ModelNodeCapabilities.model_validate(
        caps.model_dump(mode="json")
    ).mcp_enabled


def test_expose_false_reads_disabled() -> None:
    caps = ModelNodeCapabilities(mcp=ModelContractMcpConfig(expose=False, tools=[]))
    assert caps.mcp_enabled is False


def test_no_mcp_block_reads_disabled() -> None:
    assert ModelNodeCapabilities().mcp_enabled is False


def test_supplied_flag_never_overrides_the_contract() -> None:
    assert ModelNodeCapabilities(mcp_enabled=True).mcp_enabled is False
    caps = ModelNodeCapabilities(mcp={"expose": False, "tools": []}, mcp_enabled=True)
    assert caps.mcp_enabled is False
    on = ModelNodeCapabilities(
        mcp={"expose": True, "tools": [_TOOL]}, mcp_enabled=False
    )
    assert on.mcp_enabled is True


def test_tool_without_access_class_is_refused() -> None:
    bad = {k: v for k, v in _TOOL.items() if k != "access_class"}
    with pytest.raises(ValueError, match="access_class"):
        ModelNodeCapabilities(mcp={"expose": True, "tools": [bad]})
