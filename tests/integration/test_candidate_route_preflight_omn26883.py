# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The candidate preflight runs for real over contract trees (OMN-26883).

Runs the shipped candidate preflight script in a real interpreter subprocess over
an on-disk contract tree: the old method/authorization dialect is refused naming
its contract, and a valid tree plus every in-repo node contract is accepted.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from deploy_agent import executor as executor_mod

guard_mod = executor_mod.load_dev_boot_guard()

pytestmark = pytest.mark.integration

_HEAD = "handler:\n  module: omnibase_infra.handlers.handler_x\n  name: HandlerX\n"
_VALID = (
    _HEAD
    + "http_routes:\n  - operation: receive\n    methods: [POST]\n    path: /v1/thing\n    auth: anonymous\n"
)
_OLD = (
    _HEAD + "http_route:\n  method: POST\n  path: /v1/thing\n  authorization: bearer\n"
)


def _run(*roots: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ}
    env.pop("BIFROST_CONTRACT_PATH", None)
    env.pop("ONEX_ACTIVE_RUNTIME_PACKAGES", None)
    return subprocess.run(
        [
            sys.executable,
            "-c",
            guard_mod.candidate_preflight_script(executor_mod),
            *map(str, roots),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _node(root: Path, name: str, text: str) -> Path:
    path = root / name / "contract.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(text)
    return path


def test_preflight_refuses_old_dialect_and_accepts_valid_tree(tmp_path: Path) -> None:
    good = tmp_path / "good"
    _node(good, "node_good", _VALID)
    assert _run(good).returncode == 0
    bad = tmp_path / "bad"
    path = _node(bad, "node_bad", _OLD)
    done = _run(bad)
    assert done.returncode != 0
    assert f"HTTP_ROUTE_CONTRACT {path}" in done.stderr


def test_preflight_accepts_every_in_repo_contract() -> None:
    done = _run()
    assert done.returncode == 0, done.stderr
