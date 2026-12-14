# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27237: the lab runtime tier check runs as a process against the real tree."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]


@pytest.mark.integration
def test_checker_process_exits_zero_on_the_real_tree() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "omnibase_infra.validation.checker_lab_runtime_tiers",
            str(REPO),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.integration
def test_checker_process_exits_one_on_a_tree_without_the_pin(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "omnibase_infra.validation.checker_lab_runtime_tiers",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )
    assert result.returncode == 1, result.stdout + result.stderr
