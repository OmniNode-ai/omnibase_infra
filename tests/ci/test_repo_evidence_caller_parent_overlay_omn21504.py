# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-21504 AC4: the repo-evidence caller passes the dod_verify overlay naming the parents.

The pinned reusable's step "Refuse a pull request that cites only a parent ticket" reads
its ``dod-verify-overlay`` input and, when it is empty, notices that no parent is listed
and succeeds. The caller passed no such input, so a pull request citing only an umbrella
ticket was never refused. The fixture script is the hosted step's own run block; the
tests run it, jq expression included, over the cited tickets.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
CALLER_PATH = ROOT / ".github" / "workflows" / "call-repo-evidence-gate.yml"
STEP_PATH = (
    ROOT / "tests" / "ci" / "fixtures" / "receipt_gate_parent_only_step_omn21504.txt"
)
PARENTS = ("OMN-19998", "OMN-17427")


def _job() -> dict[str, Any]:
    caller = yaml.safe_load(CALLER_PATH.read_text(encoding="utf-8"))
    job: dict[str, Any] = caller["jobs"]["repo-evidence"]
    return job


def _caller_overlay() -> str:
    overlay = _job()["with"].get("dod-verify-overlay")
    assert overlay, "the caller passes no dod-verify-overlay input"
    return str(overlay)


def _run_step(overlay: str, cited: list[str], tmp_path: Path) -> tuple[int, str]:
    (tmp_path / "dod").mkdir(exist_ok=True)
    (tmp_path / "dod" / "tickets.txt").write_text(
        "".join(f"{t}\n" for t in cited), encoding="utf-8"
    )
    done = subprocess.run(
        ["bash", str(STEP_PATH)],
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "RUNNER_TEMP": str(tmp_path),
            "DOD_VERIFY_OVERLAY": overlay,
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    return done.returncode, done.stdout + done.stderr


def test_caller_passes_overlay_listing_both_parents() -> None:
    overlay = json.loads(_caller_overlay())
    assert overlay["schema_version"] == "dod_verify.v1"
    assert sorted(overlay["parent_tickets"]) == sorted(PARENTS)


def test_fixture_step_header_names_the_pinned_reusable() -> None:
    pinned = _job()["uses"].rsplit("@", 1)[1]
    header = STEP_PATH.read_text(encoding="utf-8")
    found = re.search(r"receipt-gate-sha: ([0-9a-f]{40})", header)
    assert found is not None and found.group(1) == pinned, (
        "re-copy the hosted step into the fixture when the caller pin moves"
    )


@pytest.mark.parametrize("parent", PARENTS)
def test_pr_citing_only_a_parent_is_refused_under_the_caller_overlay(
    parent: str, tmp_path: Path
) -> None:
    code, out = _run_step(_caller_overlay(), [parent], tmp_path)
    assert code == 1
    assert f"cites only parent ticket(s) {parent}" in out


def test_pr_citing_a_task_ticket_beside_a_parent_is_not_refused(
    tmp_path: Path,
) -> None:
    code, out = _run_step(_caller_overlay(), ["OMN-19998", "OMN-21504"], tmp_path)
    assert code == 0, out


def test_same_title_is_verified_normally_under_an_overlay_omitting_the_ticket(
    tmp_path: Path,
) -> None:
    omitting = json.dumps({"schema_version": "dod_verify.v1", "parent_tickets": []})
    code, out = _run_step(omitting, ["OMN-19998"], tmp_path)
    assert code == 0, out


def test_absent_overlay_refuses_nothing(tmp_path: Path) -> None:
    code, out = _run_step("", ["OMN-19998"], tmp_path)
    assert code == 0
    assert "no dod_verify overlay configured" in out
