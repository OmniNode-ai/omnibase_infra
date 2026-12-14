# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27110: the dev runtime owns the claude hook-events projection, no member does.

The hook-event topic has one partition, so its consumer group has one working
member. A member on h051 held it, and nothing could redeploy that member: no deploy
agent runs on h051, and a member command for another host is refused as
``foreign_member`` (OMN-27442). The member's container exited on 2026-12-13, the dev
runtime's declared exclusion kept it from attaching the node, and the group sat empty
with 270,000 events unread while the capture topic kept receiving (read 2026-12-14).
The dev profile therefore attaches the node, boot priority names it, and no member row
selects it, so the group has exactly one owner.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from omnibase_infra.models.runtime.model_runtime_lane_node_exclusion import (
    LANE_PROFILE_PREFIX,
    ModelRuntimeLaneNodeExclusion,
)
from omnibase_infra.models.runtime.model_runtime_node_selection import (
    ModelRuntimeNodeSelection,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
CONTRACTS_DIR = REPO_ROOT / "contracts"
MEMBER_HOSTS = REPO_ROOT / "config" / "dev_member_hosts.yaml"
POLICY_ENV = REPO_ROOT / "docker" / "runtime-policy.env"
NODE = "projection_claude_hook_events"
DEV_LANE = f"{LANE_PROFILE_PREFIX}dev"


def _dev_environ() -> dict[str, str]:
    return {"ONEX_RUNTIME_LANE": DEV_LANE, "ONEX_CONTRACTS_DIR": str(CONTRACTS_DIR)}


def test_no_dev_member_selects_the_hook_events_node() -> None:
    members = yaml.safe_load(MEMBER_HOSTS.read_text(encoding="utf-8"))["members"]

    assert [m["host"] for m in members if NODE in m["nodes"]] == []


def test_dev_profile_attaches_the_hook_events_node() -> None:
    assert ModelRuntimeNodeSelection.from_env(_dev_environ()).admits(NODE)


def test_dev_profile_does_not_declare_the_node_excluded() -> None:
    entry = ModelRuntimeLaneNodeExclusion.load(
        ModelRuntimeLaneNodeExclusion.declaration_path(CONTRACTS_DIR)
    ).entry_for(DEV_LANE)

    assert NODE not in entry.excluded_contracts


def test_dev_main_boot_priority_names_the_node() -> None:
    line = next(
        ln
        for ln in POLICY_ENV.read_text(encoding="utf-8").splitlines()
        if ln.startswith("DEV_RUNTIME_MAIN_BOOT_PRIORITY_CONTRACTS=")
    )

    assert NODE in line.partition("=")[2].split(",")


def test_a_node_the_profile_excludes_is_still_not_attached() -> None:
    """Control: the exclusion list still works, for a node it names."""
    entry = ModelRuntimeLaneNodeExclusion.load(
        ModelRuntimeLaneNodeExclusion.declaration_path(CONTRACTS_DIR)
    ).entry_for(DEV_LANE)
    excluded = sorted(entry.excluded_contracts)[0]

    assert not ModelRuntimeNodeSelection.from_env(_dev_environ()).admits(excluded)
