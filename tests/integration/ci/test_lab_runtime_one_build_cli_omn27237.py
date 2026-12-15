# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27237: the tier check process judges recorded image digest readings."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SAMPLES = REPO / "tests/ci/fixtures/lab_runtime_tiers"


def _run(readings: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "omnibase_infra.validation.checker_lab_runtime_tiers",
            str(REPO),
            "--readings",
            str(SAMPLES / readings),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )


@pytest.mark.integration
def test_process_admits_one_digest_across_the_three_runtimes() -> None:
    result = _run("readings_one_digest_good.json")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.integration
def test_process_refuses_split_digests() -> None:
    result = _run("readings_split_digest_bad.json")
    assert result.returncode == 1
    assert "different image digests" in result.stderr
