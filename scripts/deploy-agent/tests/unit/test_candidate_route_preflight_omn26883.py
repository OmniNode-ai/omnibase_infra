# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The candidate-image preflight parses every contract route (OMN-26883)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from deploy_agent import executor as executor_mod

guard_mod = executor_mod.load_dev_boot_guard()

pytestmark = [pytest.mark.unit, pytest.mark.dev_boot_guard]

VALID = """\
handler:
  module: omnibase_infra.handlers.handler_x
  name: HandlerX
http_routes:
  - operation: receive
    methods: [POST]
    path: /v1/thing
    auth: anonymous
"""

OLD_DIALECT = """\
handler:
  module: omnibase_infra.handlers.handler_x
  name: HandlerX
http_route:
  method: POST
  path: /v1/thing
  authorization: bearer
"""


def _run(*contracts: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ}
    env.pop("BIFROST_CONTRACT_PATH", None)
    env.pop("ONEX_ACTIVE_RUNTIME_PACKAGES", None)
    return subprocess.run(
        [
            sys.executable,
            "-c",
            guard_mod.candidate_preflight_script(executor_mod),
            *map(str, contracts),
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


def test_old_dialect_route_is_refused_naming_the_contract(tmp_path: Path) -> None:
    bad = _node(tmp_path, "node_bad", OLD_DIALECT)
    _node(tmp_path, "node_good", VALID)
    done = _run(tmp_path)
    assert done.returncode != 0
    lines = [x for x in done.stderr.splitlines() if x.startswith("HTTP_ROUTE_CONTRACT")]
    assert len(lines) == 1
    assert str(bad) in lines[0]
    assert "node_good" not in done.stderr


def test_valid_routes_pass_unchanged(tmp_path: Path) -> None:
    _node(tmp_path, "node_good", VALID)
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr


def test_in_repo_contracts_all_pass() -> None:
    done = _run()
    assert done.returncode == 0, done.stderr
