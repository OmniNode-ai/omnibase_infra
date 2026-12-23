# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Replay of a recorded pr-head receipt as a carry-over (OMN-19566, decision D2).

The recording is the receipt the lab pool minted for omnibase_infra#4809. Only
``handler_kind`` and ``carried_from`` are altered here, to make it the carried
receipt of each kind, and it is judged by the real ``verify-pr-head`` command.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
RECEIPTS = REPO_ROOT / "scripts" / "ci" / "lab_pass_receipt.py"


def _verify(tmp_path: Path, receipt: dict[str, Any], kind: str) -> str:
    subject = dict(receipt["subject"], handler_kind=kind, carried_from="a" * 40)
    path = tmp_path / f"{kind}.json"
    path.write_text(json.dumps(dict(receipt, subject=subject)), encoding="utf-8")
    argv = [sys.executable, str(RECEIPTS), "verify-pr-head", "--receipt", str(path)]
    argv += ["--repo", subject["repo"], "--pr", str(subject["pr_number"])]
    argv += ["--head-sha", receipt["sha"], "--profile-id", subject["profile_id"]]
    argv += ["--profile-version", subject["profile_version"]]
    argv += ["--current-pr-diff-digest", subject["pr_diff_digest"]]
    for row in receipt["checks"]:
        argv += ["--mandatory-check", row["name"]]
    done = subprocess.run(
        argv, cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    return str(json.loads(done.stdout)["token"])


@pytest.mark.live_contact(
    "tests/ci/fixtures/lab_proof_receipt_omnibase_infra_4809_omn19566.json"
)
def test_a_recorded_receipt_carries_over_only_for_the_allowlisted_kinds(
    tmp_path: Path, recorded_response: dict[str, object]
) -> None:
    response = cast("dict[str, Any]", recorded_response["response"])
    receipt = cast("dict[str, Any]", response["receipt"])
    assert _verify(tmp_path, receipt, "script_replay") == "ACCEPTED"
    assert _verify(tmp_path, receipt, "plugin_session") == "CARRY_OVER_RUNTIME_PROFILE"
