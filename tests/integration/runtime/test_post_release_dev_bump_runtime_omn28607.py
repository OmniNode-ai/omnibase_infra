# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""RuntimeLocal drives the post-release dev bump and persists its readback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnibase_core.runtime.runtime_local import RuntimeLocal
from omnibase_infra.models.model_post_release_dev_bump_request import (
    ModelPostReleaseDevBumpRequest,
)
from omnibase_infra.models.model_post_release_dev_bump_result import (
    ModelPostReleaseDevBumpResult,
)
from tests.ci.test_post_release_dev_bump_evidence_omn13912 import (
    BUMP_TEST,
    CONTRACT,
    NODE_CONTRACT,
    _bump_items,
    _run_bump_test,
    _tree,
)

pytestmark = pytest.mark.integration


def test_runtime_bumps_dev_and_writes_evidence(tmp_path: Path) -> None:
    root = _tree(tmp_path / "tree", "0.99.2")
    request = ModelPostReleaseDevBumpRequest(
        released_version="0.99.1", repo_root=str(root)
    )
    request_path = tmp_path / "request.json"
    request_path.write_text(request.model_dump_json(), encoding="utf-8")
    state = tmp_path / "runtime-state"
    runtime = RuntimeLocal(
        workflow_path=NODE_CONTRACT,
        state_root=state,
        input_path=request_path,
        backend_overrides={"event_bus": "inmemory"},
        timeout=10,
    )
    runtime.run()
    readback = json.loads((state / "workflow_result.json").read_text())
    result = ModelPostReleaseDevBumpResult.model_validate(readback["terminal_payload"])
    assert runtime.exit_code == readback["exit_code"] == 0
    assert result.success
    assert result.written_paths == (CONTRACT, BUMP_TEST)
    assert len(_bump_items(root)) == 1
    bump_test = _run_bump_test(root)
    assert bump_test.returncode == 0, bump_test.stdout + bump_test.stderr
