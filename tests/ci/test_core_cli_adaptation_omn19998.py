# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Core 0.47.85 adaptation: the image launcher and the MCP access class (OMN-19998).

Core 0.47.85 declares no ``onex`` script and requires an access class on every
MCP tool declaration. These tests fail on the merge base, which has neither.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_runner_image_onex_launcher_runs_core_cli_module() -> None:
    text = (REPO_ROOT / "docker" / "runners" / "Dockerfile").read_text(encoding="utf-8")
    assert "-m omnibase_core.cli.cli_commands" in text
    assert "> /opt/onex-ledger-client/bin/onex" in text
    assert "chmod 0755 /opt/onex-ledger-client/bin/onex" in text


def test_mcp_wrapper_entry_names_read_access_class() -> None:
    text = (
        REPO_ROOT
        / "src"
        / "omnibase_infra"
        / "models"
        / "mcp"
        / "model_mcp_wrapper_tool_entry.py"
    ).read_text(encoding="utf-8")
    assert "access_class=EnumMcpToolAccessClass.READ" in text


def test_registration_orchestrator_mcp_tool_names_write_access_class() -> None:
    text = (
        REPO_ROOT
        / "src"
        / "omnibase_infra"
        / "nodes"
        / "node_registration_orchestrator"
        / "contract.yaml"
    ).read_text(encoding="utf-8")
    assert 'access_class: "write"' in text
