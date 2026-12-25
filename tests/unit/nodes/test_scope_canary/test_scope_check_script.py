# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The scope-check command producer holds no manifest location of its own."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "src/omnibase_infra/nodes/node_scope_workflow_orchestrator/bin/scope_check.sh"
)


def _run(
    tmp_path: Path, *args: str, manifest_env: str | None = None
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the script with stand-ins for kcat and uuidgen on PATH."""
    published = tmp_path / "published.json"
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name, body in (
        ("kcat", f'cat > "{published}"'),
        ("uuidgen", "echo 00000000-0000-0000-0000-000000000001"),
    ):
        stub = stubs / name
        stub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        stub.chmod(0o755)
    env = {"PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}", "HOME": str(tmp_path)}
    if manifest_env is not None:
        env["SCOPE_MANIFEST_PATH"] = manifest_env
    bash = shutil.which("bash")
    assert bash is not None
    result = subprocess.run(
        [bash, str(SCRIPT), "plan.md", *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return result, published


@pytest.mark.parametrize("manifest_env", [None, ""])
def test_publishes_nothing_without_a_supplied_manifest_path(
    tmp_path: Path, manifest_env: str | None
) -> None:
    result, published = _run(tmp_path, manifest_env=manifest_env)

    assert result.returncode != 0
    assert "SCOPE_MANIFEST_PATH" in result.stderr
    assert not published.exists()


@pytest.mark.parametrize(
    ("args", "manifest_env"),
    [((), "from-env.json"), (("--output", "from-flag.json"), None)],
)
def test_publishes_the_supplied_manifest_path(
    tmp_path: Path, args: tuple[str, ...], manifest_env: str | None
) -> None:
    result, published = _run(tmp_path, *args, manifest_env=manifest_env)

    assert result.returncode == 0, result.stderr
    expected = manifest_env or args[1]
    assert json.loads(published.read_text(encoding="utf-8"))["output_path"] == expected
