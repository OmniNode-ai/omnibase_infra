# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24202: the contract's source check reads the checked-out tree and can fail.

The check once read the PR branch through ``gh api``, so it passed at the merge
base too and repo-evidence / dod-verify refused it as an always-pass control.
It now greps the tree it runs in: it passes when the name is present and fails
when the source lacks it.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_ID = "dod-omn24202-env-identity-source"
SOURCE = Path("src/omnibase_infra/handlers/lane_kafka_event_bus_config.py")


def _command() -> str:
    contract = yaml.safe_load((REPO_ROOT / "contracts" / "OMN-24202.yaml").read_text())
    (item,) = [e for e in contract["dod_evidence"] if e["id"] == EVIDENCE_ID]
    (check,) = item["checks"]
    value = check["check_value"]
    assert isinstance(value, str)
    return value


def _run(tmp_path: Path, source: str) -> subprocess.CompletedProcess[str]:
    target = tmp_path / SOURCE
    target.parent.mkdir(parents=True)
    target.write_text(source)
    return subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", _command()],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_check_passes_when_the_name_is_present(tmp_path: Path) -> None:
    assert _run(tmp_path, "_USERNAME_NAME = 'KAFKA_SASL_USERNAME'\n").returncode == 0


def test_check_fails_when_the_name_is_absent(tmp_path: Path) -> None:
    assert _run(tmp_path, "x = 1\n").returncode != 0


def test_check_passes_on_the_real_source() -> None:
    result = subprocess.run(
        ["bash", "-c", _command()], cwd=REPO_ROOT, capture_output=True, check=False
    )
    assert result.returncode == 0
