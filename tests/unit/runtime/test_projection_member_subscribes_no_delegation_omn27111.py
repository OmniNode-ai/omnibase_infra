# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27111: a projection-only dev member subscribes no delegation orchestrator topic.

The members declared in ``config/dev_member_hosts.yaml`` (h051, h202) run the main
role with ``ONEX_RUNTIME_NODE_SELECTION`` naming projection nodes only. The kernel
registered the omnimarket delegation plugin regardless, so each member subscribed the
delegation orchestrator in its own consumer group with no handler and sent every
delegation event to the dead-letter topic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.models.runtime.model_runtime_node_selection import (
    ENV_RUNTIME_NODE_SELECTION,
    ModelRuntimeNodeSelection,
)

pytestmark = pytest.mark.unit

SPEC = Path(__file__).resolve().parents[3] / "config" / "dev_member_hosts.yaml"


def _members() -> list[dict[str, Any]]:
    loaded = yaml.safe_load(SPEC.read_text("utf-8"))
    return list(loaded["members"])


@pytest.fixture(autouse=True)
def _omnimarket_active(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ONEX_ACTIVE_RUNTIME_PACKAGES", "omnibase_infra,omnimarket")


@pytest.mark.parametrize("member", _members(), ids=lambda m: str(m["host"]))
def test_projection_member_subscribes_no_delegation(
    member: dict[str, Any],
) -> None:
    selection = ModelRuntimeNodeSelection.from_env(
        {ENV_RUNTIME_NODE_SELECTION: ",".join(member["nodes"])}
    )
    assert selection.is_active
    assert selection.admits_delegation_plugin() is False


def test_unselected_main_runtime_still_registers_delegation() -> None:
    assert ModelRuntimeNodeSelection.from_env({}).admits_delegation_plugin()


def test_a_selection_naming_the_orchestrator_registers_delegation() -> None:
    selection = ModelRuntimeNodeSelection.from_env(
        {ENV_RUNTIME_NODE_SELECTION: "node_delegation_orchestrator"}
    )
    assert selection.admits_delegation_plugin()


def test_inactive_omnimarket_package_registers_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ONEX_ACTIVE_RUNTIME_PACKAGES", "omnibase_infra")
    assert not ModelRuntimeNodeSelection.from_env({}).admits_delegation_plugin()
