# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19513: the dev runtime profile leaves the claude hook-events projection to its member.

The hook-event topic has one partition, so its consumer group has one working
member. The dev projection member (``config/dev_member_hosts.yaml``) carries
``projection_claude_hook_events``; a dev-profile runtime that also attaches it
joins the same group, is assigned nothing, and forces a rebalance each time it
restarts (generation 5162 to 5167 in an hour, read 2026-12-12). The dev profile's
declared exclusion therefore names the node, and a runtime that selects it by
name still attaches it.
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
NODE = "projection_claude_hook_events"
DEV_LANE = f"{LANE_PROFILE_PREFIX}dev"


def _dev_environ() -> dict[str, str]:
    return {"ONEX_RUNTIME_LANE": DEV_LANE, "ONEX_CONTRACTS_DIR": str(CONTRACTS_DIR)}


def test_a_dev_member_carries_the_hook_events_node() -> None:
    """The node has a carrier other than the dev runtime, so excluding it leaves it owned."""
    members = yaml.safe_load(MEMBER_HOSTS.read_text(encoding="utf-8"))["members"]

    assert [m["host"] for m in members if NODE in m["nodes"]]


def test_dev_profile_does_not_attach_the_hook_events_node() -> None:
    assert not ModelRuntimeNodeSelection.from_env(_dev_environ()).admits(NODE)


def test_dev_profile_declares_the_node_excluded_and_not_needed() -> None:
    declaration = ModelRuntimeLaneNodeExclusion.load(
        ModelRuntimeLaneNodeExclusion.declaration_path(CONTRACTS_DIR)
    )
    entry = declaration.entry_for(DEV_LANE)

    assert NODE in entry.excluded_contracts
    assert NODE not in entry.required_contracts
    assert NODE not in entry.reached_contracts


def test_a_runtime_selecting_the_node_still_attaches_it() -> None:
    """Positive control: the member's selection admits it; the exclusion is the dev profile's."""
    selection = ModelRuntimeNodeSelection.from_env(
        {"ONEX_RUNTIME_NODE_SELECTION": NODE}
    )

    assert selection.admits(NODE)


def test_another_dev_node_is_still_attached() -> None:
    """Control: the exclusion names one node, not the whole profile."""
    entry = ModelRuntimeLaneNodeExclusion.load(
        ModelRuntimeLaneNodeExclusion.declaration_path(CONTRACTS_DIR)
    ).entry_for(DEV_LANE)
    kept = sorted(entry.required_contracts)[0]

    assert ModelRuntimeNodeSelection.from_env(_dev_environ()).admits(kept)
