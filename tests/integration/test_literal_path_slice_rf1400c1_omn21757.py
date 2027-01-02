# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The two real command lines refuse to guess a path (OMN-21757, rf1400-c1)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _run(*argv: str) -> subprocess.CompletedProcess[str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("DEPLOY_AGENT_STATE_DIR", "OMN21757_UNSET_KEY")
    }
    return subprocess.run(
        [sys.executable, *argv],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.integration
def test_c11_probe_refuses_a_store_key_without_an_identity_file() -> None:
    completed = _run(
        "scripts/ci/c11_negative_paths_probe.py",
        "--base-url",
        "http://127.0.0.1:9",
        "--other-tenant-slug",
        "other",
        "--credential-env",
        "OMN21757_UNSET_KEY",
        "--credential-store-key",
        "STORE_KEY_NAME",
    )
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert "--credential-identity-file" in completed.stderr


@pytest.mark.integration
def test_register_refuses_without_the_variable_or_a_named_unit_file() -> None:
    completed = _run(
        "-m",
        "omnibase_infra.handlers.handler_dev_lane_branch_install",
        "register",
        "--lane=dev",
        "--repo=omnimarket",
        "--branch=b",
        "--head=" + "a" * 40,
        "--ticket=OMN-21757",
        "--registered-by=test",
        "--service=omninode-runtime",
        "--file=/app/x.py=x.py",
        "--expires-in-hours=1",
    )
    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert "--agent-unit-file" in completed.stdout + completed.stderr
