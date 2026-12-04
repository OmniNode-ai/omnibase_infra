# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Integration: the overlay revision step writes pins under WORKSPACE_ROOT (OMN-26725).

Runs the real ``runtime_overlay_revision.apply`` against a temporary registry root of
eight real git clones, with a module that names ``WORKSPACE_ROOT`` as the deploy agent's
executor does, and a module that does not (the recorded failure, where the agent handed
over itself).
"""

from __future__ import annotations

import json
import os
import subprocess
import types
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_overlay_revision as overlay,
)

pytestmark = pytest.mark.integration

_REPO_ROOT = Path(overlay.__file__).resolve().parents[4]


def _git(clone: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-C",
            str(clone),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@e.invalid",
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
        env=scrub_git_location_env(os.environ),
    ).stdout.strip()


def _module(**names: str) -> types.ModuleType:
    module = types.ModuleType("fake_executor")
    module.__file__ = str(_REPO_ROOT / "scripts/deploy-agent/deploy_agent/executor.py")
    for key, value in names.items():
        setattr(module, key, value)
    return module


def test_apply_writes_eight_pins_under_workspace_root(tmp_path: Path) -> None:
    registry = tmp_path / "registry"
    module = _module(WORKSPACE_ROOT=str(registry))
    declared = overlay.product_clone_pin_declaration(module)
    clones: list[Path] = []
    for name in cast("Sequence[object]", declared["repositories"]):
        clone = registry / str(name)
        clone.mkdir(parents=True)
        _git(clone, "init", "-q")
        _git(clone, "commit", "-q", "--allow-empty", "-m", "first")
        clones.append(clone)

    overlay.apply(module, tmp_path / "state", {}, "")

    path = registry / ".onex_state" / "product-clone-pin" / "pins.json"
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert len(loaded["pins"]) == 8
    assert {p["pinned_sha"] for p in loaded["pins"]} == {
        _git(c, "rev-parse", "HEAD") for c in clones
    }


def test_apply_refuses_a_module_without_workspace_root(tmp_path: Path) -> None:
    with pytest.raises(overlay.OverlayRevisionError, match="WORKSPACE_ROOT"):
        overlay.apply(_module(), tmp_path / "state", {}, "")
    assert not list(tmp_path.rglob("pins.json"))
