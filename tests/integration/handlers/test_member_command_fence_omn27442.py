# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The member command fence, loaded from its contract and the agent entry (OMN-27442)."""

from __future__ import annotations

import importlib
import runpy
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "src/omnibase_infra/nodes/node_member_command_fence_compute"
ENTRY = ROOT / "src/omnibase_infra/handlers/member_command_fence/agent_entry.py"


def test_the_contract_declared_handler_refuses_a_foreign_member_through_the_agent_entry() -> (
    None
):
    spec = yaml.safe_load((NODE / "contract.yaml").read_text())["handler_routing"][
        "handlers"
    ][0]["handler"]
    assert getattr(importlib.import_module(spec["module"]), spec["name"])

    fence = runpy.run_path(str(ENTRY))["MemberCommandFence"]()
    with patch("platform.node", return_value="bravo.lab.example"):
        assert fence("delegation:alpha").foreign is True
        assert fence("delegation:bravo").foreign is False
        assert fence("").foreign is False


def test_the_agent_entry_and_the_redeploy_node_read_one_key_parser() -> None:
    """OMN-28269: both load by path, and both ask the same model for the key's parts."""
    from omnibase_infra.models.model_member_key import ModelMemberKey
    from omnibase_infra.nodes.node_dev_member_redeploy_effect import (
        runtime_dev_member_redeploy as redeploy,
    )

    fence = runpy.run_path(str(ENTRY))["MemberCommandFence"]()
    with patch("platform.node", return_value="bravo.lab.example"):
        for member in ("bravo", "delegation:bravo", "delegation:alpha"):
            host = ModelMemberKey.parse(member).host
            assert redeploy.member_key(member)[1] == host
            assert fence(member).foreign is (host != "bravo")
