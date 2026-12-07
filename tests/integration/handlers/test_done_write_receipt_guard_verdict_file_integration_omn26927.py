# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A refused Done write names its verdict file and verifier revision (OMN-26927).

Recorded failure: OMN-26471 and OMN-26656 stayed open on the closer because a
refusal keeps only 300 characters of reason, so no lane could read the failing
check's output or the revision of the tree the verifier ran in.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)
from omnibase_infra.handlers.done_write_receipt_guard import (
    DoneWriteReceiptGuard,
)

pytestmark = pytest.mark.integration

REASON_CAP = 300
_MESSAGE = "".join(f"{i % 10}" for i in range(2999)) + "Z"  # 3000 chars, tail marked


def _guard(
    verdict: dict[str, object], *, state_dir: Path, cwd: str
) -> DoneWriteReceiptGuard:
    async def _run(
        ticket_id: str, cwd: str, timeout: float
    ) -> tuple[dict[str, object] | None, int, str]:
        return (
            {"result_model": "omnimarket.ModelDodVerifyState", "result": verdict},
            1,
            "",
        )

    return DoneWriteReceiptGuard(run_dod_verify=_run, cwd=cwd, state_dir=str(state_dir))


def _failed_verdict() -> dict[str, object]:
    return {
        "status": "failed",
        "total_checks": 1,
        "verified_count": 0,
        "failed_count": 1,
        "checks": [
            {"evidence_id": "dod-own-key", "status": "failed", "message": _MESSAGE}
        ],
    }


def _repo(path: Path) -> str:
    subprocess.run(
        ["git", "init", "-q", str(path)],
        check=True,
        env=scrub_git_location_env(os.environ),
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "x",
        ],
        check=True,
        env=scrub_git_location_env(os.environ),
    )
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=scrub_git_location_env(os.environ),
    ).stdout.strip()


def test_refusal_names_file_and_revision_and_file_holds_whole_message(
    tmp_path: Path,
) -> None:
    sha = _repo(tmp_path / "tree")
    state = tmp_path / "state"
    decision = asyncio.run(
        _guard(_failed_verdict(), state_dir=state, cwd=str(tmp_path / "tree")).decide(
            ticket_id="OMN-26656", description=""
        )
    )
    assert not decision.allowed
    assert len(decision.reason) <= REASON_CAP
    files = list(state.rglob("OMN-26656-*.json"))
    assert len(files) == 1
    name = files[0].name
    assert name in decision.reason
    assert sha[:12] in decision.reason
    assert decision.reason.index(name) < decision.reason.index("dod-own-key")
    assert decision.reason.index(sha[:12]) < decision.reason.index("dod-own-key")
    record = json.loads(files[0].read_text(encoding="utf-8"))
    assert record["revision"] == sha
    assert record["verdict"]["checks"][0]["message"] == _MESSAGE
    assert record["failing_output_tails"]["dod-own-key"] == _MESSAGE[-2000:]


def test_revision_unknown_with_reason_when_cwd_is_no_git_tree(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    decision = asyncio.run(
        _guard(_failed_verdict(), state_dir=tmp_path / "state", cwd=str(plain)).decide(
            ticket_id="OMN-26471", description=""
        )
    )
    assert "unknown" in decision.reason[:REASON_CAP]
    assert "dod-own-key" in decision.reason


def test_unwritable_state_dir_still_refuses_and_says_so(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("file", encoding="utf-8")
    decision = asyncio.run(
        _guard(_failed_verdict(), state_dir=blocker / "sub", cwd="").decide(
            ticket_id="OMN-26471", description=""
        )
    )
    assert not decision.allowed
    assert "unwritten" in decision.reason
    assert "dod-own-key" in decision.reason
