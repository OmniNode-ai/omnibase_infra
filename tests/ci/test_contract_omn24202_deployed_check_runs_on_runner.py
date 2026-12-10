# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24202: the contract's deployed-source check survives a large source.

The check read the lane config source through ``gh api | base64 -d | grep -q``.
``grep -q`` exits at its first match, the writers upstream then die of SIGPIPE
and the pipeline exits 141 under ``pipefail``, so repo-evidence / dod-verify
failed with ``exit_code=141`` on a source that carried the name. Each test runs
the contract's own command with a fake ``gh`` that serves a source larger than
a pipe buffer: it must pass when the name is present and fail when it is not.
"""

from __future__ import annotations

import base64
import os
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_ID = "dod-omn24202-deployed-env-identity"
NAME_LINE = "_USERNAME_NAME = 'KAFKA_SASL_USERNAME'\n"
FILLER = "# filler line that keeps the source larger than a pipe buffer\n" * 20000


def _command() -> str:
    contract = yaml.safe_load((REPO_ROOT / "contracts" / "OMN-24202.yaml").read_text())
    (item,) = [e for e in contract["dod_evidence"] if e["id"] == EVIDENCE_ID]
    (check,) = item["checks"]
    value = check["check_value"]
    assert isinstance(value, str)
    return value


def _run(tmp_path: Path, source: str) -> subprocess.CompletedProcess[str]:
    payload = tmp_path / "payload.txt"
    payload.write_text(base64.b64encode(source.encode()).decode())
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_gh = bin_dir / "gh"
    fake_gh.write_text(f"#!/bin/sh\ncat '{payload}'\n")
    fake_gh.chmod(fake_gh.stat().st_mode | stat.S_IXUSR)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    return subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", _command()],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )


def test_check_passes_when_the_name_leads_a_large_source(tmp_path: Path) -> None:
    result = _run(tmp_path, NAME_LINE + FILLER)
    assert result.returncode == 0, result.returncode


def test_check_fails_when_the_name_is_absent(tmp_path: Path) -> None:
    assert _run(tmp_path, FILLER).returncode != 0
