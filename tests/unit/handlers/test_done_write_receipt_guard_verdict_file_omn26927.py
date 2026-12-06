# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A refused Done write names its verdict file and verifier revision (OMN-26927).

Recorded failure: the 300-character refusal reason kept the head of a failing
check's message, so no lane could read the verifier's failing output or the
revision of the tree it ran in. The guard now writes the whole verdict to a file
under the runtime state directory and names that file and the revision first.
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
    MAX_REFUSAL_REASON_CHARS,
    DoneWriteReceiptGuard,
)

pytestmark = pytest.mark.unit

_MESSAGE = "".join(chr(ord("a") + (i % 26)) for i in range(3000))


def _verdict() -> dict[str, object]:
    return {
        "status": "failed",
        "total_checks": 1,
        "verified_count": 0,
        "failed_count": 1,
        "checks": [
            {"evidence_id": "dod-bad", "status": "failed", "message": _MESSAGE},
        ],
    }


def _guard(cwd: str, state_dir: str) -> DoneWriteReceiptGuard:
    async def _run(
        ticket_id: str, cwd: str, timeout: float
    ) -> tuple[dict[str, object] | None, int, str]:
        return (
            {"result_model": "omnimarket.ModelDodVerifyState", "result": _verdict()},
            1,
            "",
        )

    return DoneWriteReceiptGuard(run_dod_verify=_run, cwd=cwd, state_dir=state_dir)


def _git_repo(path: Path) -> str:
    path.mkdir()
    for argv in (
        ["init", "-q"],
        [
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
    ):
        subprocess.run(
            ["git", "-C", str(path), *argv],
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


def test_reason_names_file_and_revision_and_file_holds_whole_message(
    tmp_path: Path,
) -> None:
    head = _git_repo(tmp_path / "tree")
    state = tmp_path / "state"
    decision = asyncio.run(
        _guard(str(tmp_path / "tree"), str(state)).decide(
            ticket_id="OMN-26471", description=""
        )
    )
    assert not decision.allowed
    assert len(decision.reason) <= MAX_REFUSAL_REASON_CHARS
    files = list(state.rglob("OMN-26471-*.json"))
    assert len(files) == 1
    assert files[0].name in decision.reason
    assert head[:12] in decision.reason
    assert decision.reason.index(files[0].name) < decision.reason.index("dod-bad")
    assert "failed_count=1" in decision.reason
    body = json.loads(files[0].read_text(encoding="utf-8"))
    assert body["revision"] == head
    assert body["verdict"]["checks"][0]["message"] == _MESSAGE
    (item,) = body["failing_items"]
    assert item["evidence_id"] == "dod-bad"
    assert item["output_tail"] == _MESSAGE[-2000:]


def test_unknown_revision_states_the_reason(tmp_path: Path) -> None:
    (tmp_path / "plain").mkdir()
    decision = asyncio.run(
        _guard(str(tmp_path / "plain"), str(tmp_path / "state")).decide(
            ticket_id="OMN-26656", description=""
        )
    )
    assert "unknown" in decision.reason
    assert len(decision.reason) <= MAX_REFUSAL_REASON_CHARS
    (path,) = (tmp_path / "state").rglob("OMN-26656-*.json")
    assert json.loads(path.read_text(encoding="utf-8"))["revision"].startswith(
        "unknown"
    )


def test_no_state_dir_keeps_the_existing_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ONEX_STATE_DIR", raising=False)
    monkeypatch.delenv("ONEX_STATE_ROOT", raising=False)
    decision = asyncio.run(
        _guard(str(tmp_path), "").decide(ticket_id="OMN-1", description="")
    )
    assert "dod-bad" in decision.reason
    assert len(decision.reason) <= MAX_REFUSAL_REASON_CHARS
