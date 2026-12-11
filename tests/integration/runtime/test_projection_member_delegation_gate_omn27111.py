# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27111: the kernel gates the delegation plugin on the member's node selection.

Reads the declared dev projection members (``config/dev_member_hosts.yaml``) and the
kernel's own bootstrap source: every member's selection must refuse the delegation
plugin, and the kernel must register that plugin only through the selection's gate,
not on the package being active alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.models.runtime import ModelRuntimeNodeSelection
from omnibase_infra.models.runtime.model_runtime_node_selection import (
    ENV_RUNTIME_NODE_SELECTION,
)

pytestmark = pytest.mark.integration

_REPO_ROOT = Path(__file__).resolve().parents[3]
_KERNEL = _REPO_ROOT / "src" / "omnibase_infra" / "runtime" / "service_kernel.py"
_MEMBERS = yaml.safe_load(
    (_REPO_ROOT / "config" / "dev_member_hosts.yaml").read_text("utf-8")
)["members"]


@pytest.fixture(autouse=True)
def _omnimarket_active(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ONEX_ACTIVE_RUNTIME_PACKAGES", "omnibase_infra,omnimarket")


@pytest.mark.parametrize("member", _MEMBERS, ids=lambda m: str(m["host"]))
def test_declared_projection_member_registers_no_delegation_plugin(
    member: dict[str, Any],
) -> None:
    selection = ModelRuntimeNodeSelection.from_env(
        {ENV_RUNTIME_NODE_SELECTION: ",".join(member["nodes"])}
    )
    assert not selection.admits_delegation_plugin()


def test_kernel_registers_delegation_plugin_only_through_the_selection_gate() -> None:
    source = _KERNEL.read_text("utf-8")
    assert "if node_selection.admits_delegation_plugin():" in source
    assert 'if is_runtime_package_active("omnimarket"):' not in source
