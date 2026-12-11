# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Integration: a refused Done write leaves a readable verdict file (OMN-26927).

Runs the guard against a real git checkout and a real state directory, with the
verifier reached through the guard's own ``run_dod_verify`` seam, and reads the
file back from disk the way a lane would.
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

pytestmark = pytest.mark.integration

_OUTPUT = "".join(chr(ord("a") + (i % 26)) for i in range(3000))


def _git(path: Path, *argv: str) -> str:
    return subprocess.run(
        ["git", "-C", str(path), *argv],
        check=True,
        capture_output=True,
        text=True,
        env=scrub_git_location_env(os.environ),
    ).stdout.strip()


def test_refusal_writes_verdict_file_readable_from_disk(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    tree.mkdir()
    _git(tree, "init", "-q")
    _git(
        tree,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "x",
    )
    head = _git(tree, "rev-parse", "HEAD")
    state = tmp_path / "state"

    async def _run(
        ticket_id: str, cwd: str, timeout: float
    ) -> tuple[dict[str, object] | None, int, str]:
        verdict = {
            "status": "failed",
            "total_checks": 1,
            "verified_count": 0,
            "failed_count": 1,
            "checks": [
                {"evidence_id": "dod-bad", "status": "failed", "message": _OUTPUT}
            ],
        }
        return (
            {"result_model": "omnimarket.ModelDodVerifyState", "result": verdict},
            1,
            "",
        )

    guard = DoneWriteReceiptGuard(
        run_dod_verify=_run, cwd=str(tree), state_dir=str(state)
    )
    decision = asyncio.run(guard.decide(ticket_id="OMN-26927", description=""))

    assert not decision.allowed
    assert len(decision.reason) <= MAX_REFUSAL_REASON_CHARS
    (path,) = state.rglob("OMN-26927-*.json")
    assert path.name in decision.reason
    assert head[:12] in decision.reason
    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["revision"] == head
    assert body["failing_items"][0]["output_tail"] == _OUTPUT[-2000:]
