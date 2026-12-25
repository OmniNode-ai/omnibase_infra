# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The branch-delete door reads its consent row through a real reader process (OMN-28262).

The script runs as its own process over a real git repository, and the reader is a
real executable named by ``ONEX_LEDGER_READER_COMMAND``. Only the bus read behind
that command is replaced.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from tests.scripts.ledger_reader_stub import LedgerReaderStub

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "delete_orphan_branch.py"
STAMP = "2026-09-21T10:00:00Z"
ROW = f"{STAMP} | OPERATOR-CONSENT | lane=operator | branch deletion"


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "clone"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-q", str(repo)],
        check=True,
        env=scrub_git_location_env(),
    )
    return repo


def _run(repo: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    base = {
        k: v
        for k, v in scrub_git_location_env().items()
        if not k.startswith("ONEX_LEDGER")
    }
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--consent",
            STAMP,
            "--repo",
            str(repo),
            "--branch",
            "absent-branch",
            "--json",
        ],
        env={**base, **env},
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_consent_row_comes_from_the_declared_reader_command(tmp_path: Path) -> None:
    stub = LedgerReaderStub(tmp_path / "stub")
    stub.set_rows(ROW)
    done = _run(_repo(tmp_path), stub.env())
    assert json.loads(done.stdout)["consent_row"] == ROW, done.stderr
    assert any("--query row-at" in call for call in stub.calls())


def test_no_declared_reader_command_refuses_and_derives_none(tmp_path: Path) -> None:
    """The append command is not turned into a reader command: the reader node is
    named by configuration, never by this package."""
    stub = LedgerReaderStub(tmp_path / "stub")
    stub.set_rows(ROW)
    env = stub.env()
    del env["ONEX_LEDGER_READER_COMMAND"]
    done = _run(_repo(tmp_path), env)
    assert done.returncode == 3, done.stdout
    assert "ONEX_LEDGER_READER_COMMAND" in done.stderr
    assert stub.calls() == []


def test_the_prune_timer_install_declares_the_reader_command() -> None:
    launchd = ROOT / "scripts" / "launchd"
    template = (launchd / "com.omninode.worktree-prune.plist.template").read_text()
    installer = (launchd / "install-worktree-prune.sh").read_text()
    assert "@ONEX_LEDGER_READER_COMMAND@" in template
    assert "s|@ONEX_LEDGER_READER_COMMAND@|" in installer
