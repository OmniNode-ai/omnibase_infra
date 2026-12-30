# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A contract's ``lifecycle_hooks`` reach the kernel's start hook executor (OMN-17446).

The kernel reads ``contract.lifecycle_hooks`` from each discovered contract.
Discovery did not load the field, so no declared start hook ever ran.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest

from omnibase_infra.runtime.auto_wiring import LifecycleHookExecutor
from omnibase_infra.runtime.auto_wiring.context import ModelAutoWiringContext
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from omnibase_infra.runtime.auto_wiring.models.model_lifecycle_hook_result import (
    ModelLifecycleHookResult,
)

pytestmark = pytest.mark.unit

_CONTRACT = """\
name: node_hooked
node_type: REDUCER_GENERIC
contract_version: {major: 1, minor: 0, patch: 0}
"""


def _contract_file(tmp_path: Path, extra: str) -> Path:
    path = tmp_path / "contract.yaml"
    path.write_text(_CONTRACT + extra, encoding="utf-8")
    return path


@pytest.mark.asyncio
async def test_a_declared_start_hook_is_discovered_and_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[str] = []

    async def on_start(context: ModelAutoWiringContext) -> ModelLifecycleHookResult:
        called.append(context.handler_id)
        return ModelLifecycleHookResult.succeeded(phase=context.phase)

    module = ModuleType("omn17446_hooks")
    monkeypatch.setattr(module, "on_start", on_start, raising=False)
    monkeypatch.setitem(sys.modules, "omn17446_hooks", module)
    path = _contract_file(
        tmp_path,
        "lifecycle_hooks:\n"
        "  on_start:\n"
        "    callable_ref: omn17446_hooks.on_start\n"
        "    required: false\n",
    )

    manifest = discover_contracts_from_paths([path])
    contract = manifest.contracts[0]
    assert contract.lifecycle_hooks is not None
    await LifecycleHookExecutor().execute_startup(
        contract.lifecycle_hooks,
        {"handler_id": contract.name, "node_kind": contract.node_type},
    )

    assert called == ["node_hooked"]


def test_a_contract_without_hooks_has_none(tmp_path: Path) -> None:
    manifest = discover_contracts_from_paths([_contract_file(tmp_path, "")])

    assert manifest.contracts[0].lifecycle_hooks is None


def test_a_malformed_hook_declaration_is_a_discovery_error(tmp_path: Path) -> None:
    path = _contract_file(
        tmp_path, "lifecycle_hooks:\n  on_start:\n    callable_ref: nodots\n"
    )

    manifest = discover_contracts_from_paths([path])

    assert manifest.total_discovered == 0
    assert manifest.total_errors == 1
