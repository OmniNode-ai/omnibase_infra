# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26783: replay a recorded readiness check through the receipt emitter."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
DIGEST = "a" * 64


def _git(repo: Path, *argv: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *argv],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        env=scrub_git_location_env(os.environ),
    ).stdout.strip()


def _commit_contract(repo: Path, lane: str, check: str, pin: str | int) -> str:
    repo.mkdir()
    _git(repo, "init", "--quiet")
    contract = repo / "contracts/OMN-26783.yaml"
    contract.parent.mkdir()
    contract.write_text(
        json.dumps(
            {
                "ticket_id": "OMN-26783",
                "requirements": [
                    {"acceptance": [{"id": "AC1", "statement": "AC1: Main is ready."}]}
                ],
                "dod_evidence": [
                    {
                        "id": f"lab-pass-{lane}-{check}",
                        "binds_ac": ["AC1"],
                        "ac_bindings": [
                            {
                                "label": "AC1",
                                "criterion_hash": pin,
                                "accepted_by": "test-author",
                                "accepted_at": "2026-09-16T00:00:00Z",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _git(repo, "add", "contracts/OMN-26783.yaml")
    _git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--quiet",
        "-m",
        "test(OMN-26783): bind the readiness check",
    )
    return _git(repo, "rev-parse", "HEAD")


@pytest.mark.live_contact(
    "tests/ci/fixtures/ci_live_contact/lab_pass_criterion_hash_omn26783.json"
)
@pytest.mark.parametrize(
    ("pin", "valid"),
    [
        pytest.param(DIGEST, True, id="bare"),
        pytest.param(f"sha256:{DIGEST}", True, id="prefixed"),
        pytest.param(f"sha256:{DIGEST[:-1]}", False, id="short"),
        pytest.param(int("1" * 64), False, id="numeric"),
    ],
)
def test_emit_binds_only_full_string_pins(
    tmp_path: Path, recorded_response: dict[str, object], pin: str | int, valid: bool
) -> None:
    provenance = cast("dict[str, str]", recorded_response["_provenance"])
    captured = json.loads(
        (ROOT / provenance["source_file"]).read_text(encoding="utf-8")
    )
    (ready_check,) = (
        check for check in captured["checks"] if check["name"] == "ready_main"
    )
    assert ready_check["ok"] is True
    checks_path = tmp_path / "checks.json"
    checks_path.write_text(json.dumps([ready_check]), encoding="utf-8")

    repo = tmp_path / "subject"
    sha = _commit_contract(repo, captured["lane"], ready_check["name"], pin)
    output = tmp_path / "receipt.json"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/ci/lab_pass_receipt.py"),
            "emit",
            "--sha",
            sha,
            "--bind-from-commit",
            str(repo),
            "--lane",
            captured["lane"],
            "--started-at",
            captured["started_at"],
            "--finished-at",
            captured["finished_at"],
            "--checks-json",
            str(checks_path),
            "--out",
            str(output),
        ],
        capture_output=True,
        check=False,
        text=True,
        env=scrub_git_location_env(os.environ),
    )
    if not valid:
        assert run.returncode == 1, run.stdout + run.stderr
        assert "ac_binding_hashes must carry full pins" in run.stderr
        assert not output.exists()
        return

    assert run.returncode == 0, run.stdout + run.stderr
    emitted = json.loads(output.read_text(encoding="utf-8"))
    assert emitted["sha"] == sha
    assert emitted["result"] == "PASS"
    (emitted_check,) = emitted["checks"]
    assert emitted_check["name"] == ready_check["name"]
    assert emitted_check["evidence"] == ready_check["evidence"]
    assert emitted_check["ac_binding_hashes"] == {"AC1": DIGEST}
