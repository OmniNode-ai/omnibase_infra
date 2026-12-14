# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""node_member_command_fence_compute classifies a member command by its host (OMN-27442)."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
CONTRACT = (
    ROOT / "src/omnibase_infra/nodes/node_member_command_fence_compute/contract.yaml"
)


def _handler() -> Any:
    spec = yaml.safe_load(CONTRACT.read_text())["handler_routing"]["handlers"][0][
        "handler"
    ]
    return getattr(importlib.import_module(spec["module"]), spec["name"])()


def _decide(member: str, agent_host: str = "bravo") -> Any:
    from omnibase_infra.models.model_member_command_fence_request import (
        ModelMemberCommandFenceRequest,
    )

    return _handler().handle(
        ModelMemberCommandFenceRequest(member=member, agent_host=agent_host)
    )


@pytest.mark.parametrize("member", ["alpha", "delegation:alpha"])
def test_a_member_for_another_host_is_foreign(member: str) -> None:
    decision = _decide(member)
    assert decision.foreign is True
    assert decision.host == "alpha"
    assert "bravo" in decision.reason


@pytest.mark.parametrize("member", ["bravo", "delegation:bravo"])
def test_a_member_for_this_host_is_not_foreign(member: str) -> None:
    decision = _decide(member)
    assert decision.foreign is False
    assert decision.host == "bravo"


def test_an_ordinary_rebuild_names_no_member_and_is_not_foreign() -> None:
    assert _decide("").foreign is False


def test_the_agent_entry_reads_this_machines_first_hostname_label() -> None:
    import runpy
    from unittest.mock import patch

    entry = runpy.run_path(
        str(ROOT / "src/omnibase_infra/handlers/member_command_fence/agent_entry.py")
    )
    fence = entry["MemberCommandFence"]()
    with patch("platform.node", return_value="BRAVO.lab.example"):
        assert fence("bravo").foreign is False
        assert fence("delegation:alpha").foreign is True
