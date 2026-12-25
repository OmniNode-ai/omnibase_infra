# SPDX-FileCopyrightText: 2026 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-17446: a contract's declared start hook reaches the kernel and runs.

The kernel reads ``lifecycle_hooks`` off the discovered contract. Discovery did
not carry the block, so a declared ``on_start`` never ran.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.runtime.auto_wiring import LifecycleHookExecutor
from omnibase_infra.runtime.auto_wiring.context import ModelAutoWiringContext
from omnibase_infra.runtime.auto_wiring.discovery import _parse_contract
from omnibase_infra.runtime.auto_wiring.models import (
    ModelDiscoveredContract,
    ModelLifecycleHookResult,
)

pytestmark = pytest.mark.unit

_CALLS: list[str] = []


async def record_start(context: ModelAutoWiringContext) -> ModelLifecycleHookResult:
    _CALLS.append(context.handler_id)
    return ModelLifecycleHookResult.succeeded("on_start")


def _discover(tmp_path: Path, extra: str) -> ModelDiscoveredContract:
    path = tmp_path / "contract.yaml"
    path.write_text(f"name: node_with_hook\nnode_type: reducer\n{extra}")
    return _parse_contract(
        contract_path=path,
        entry_point_name="node_with_hook",
        package_name="pkg",
        package_version="1.0.0",
    )


async def test_a_declared_on_start_hook_is_discovered_and_runs(tmp_path: Path) -> None:
    contract = _discover(
        tmp_path,
        "lifecycle_hooks:\n  on_start:\n"
        f"    callable_ref: {__name__}.record_start\n",
    )
    assert contract.lifecycle_hooks is not None
    _CALLS.clear()

    results = await LifecycleHookExecutor().execute_startup(
        contract.lifecycle_hooks,
        {
            "handler_id": contract.name,
            "node_kind": contract.node_type,
            "contract_version": str(contract.contract_version),
        },
    )

    assert [r.success for r in results] == [True]
    assert _CALLS == ["node_with_hook"]


def test_a_contract_without_hooks_declares_none(tmp_path: Path) -> None:
    assert _discover(tmp_path, "").lifecycle_hooks is None


def test_an_invalid_hook_block_fails_discovery(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="on_stat"):
        _discover(tmp_path, "lifecycle_hooks:\n  on_stat: {}\n")
