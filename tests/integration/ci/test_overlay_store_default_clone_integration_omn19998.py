# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""An empty overlay revision names the declared overlay clone as the store root (OMN-19998).

Runs the real ``apply`` against the real node contract declaration and a real folder
tree on disk; nothing is mocked.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import pytest

from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_overlay_revision as module,
)

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]


def _execution(workspace_root: Path) -> ModuleType:
    """A stand-in for the deploy agent's executor module, located in this checkout."""
    execution = ModuleType("deploy_agent.executor")
    execution.WORKSPACE_ROOT = str(workspace_root)
    execution.__file__ = str(
        REPO_ROOT / "scripts/deploy-agent/deploy_agent/executor.py"
    )
    return execution


def test_empty_revision_names_the_clone_overlay_folder(tmp_path: Path) -> None:
    declared = module.declaration(_execution(tmp_path / "registry"))
    clone = tmp_path / "clone"
    folder = clone / str(declared["overlay_dir"])
    folder.mkdir(parents=True)
    environ = {str(declared["clone_env"]): str(clone)}
    module.apply(_execution(tmp_path / "registry"), tmp_path / "state", environ, "")
    assert environ[str(declared["store_root_env"])] == str(folder)


def test_root_set_another_way_is_left_alone(tmp_path: Path) -> None:
    declared = module.declaration(_execution(tmp_path / "registry"))
    clone = tmp_path / "clone"
    (clone / str(declared["overlay_dir"])).mkdir(parents=True)
    root_env = str(declared["store_root_env"])
    environ = {str(declared["clone_env"]): str(clone), root_env: "/srv/other"}
    module.apply(_execution(tmp_path / "registry"), tmp_path / "state", environ, "")
    assert environ[root_env] == "/srv/other"
