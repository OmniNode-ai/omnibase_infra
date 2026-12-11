# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26620 Amendment 23 fixer f2, item 5: an older onex's loose state folders are tightened.

An older onex left ~/.onex_state and runs/ at 0775. A run folder made now is 0700 but its
parents stayed open, so the prompts and answers were still listable by the group.

Failure modes: the state root stays loose (F1); runs/ stays loose (F2); a folder another
user owns is chmod-ed (F3, cannot be run here as one user, so the owner test uses a stub);
a folder that does not exist is created loose (F4).
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from omnibase_infra.cli import cli_delegate

pytestmark = pytest.mark.unit


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_an_existing_loose_state_root_and_runs_folder_become_private(
    tmp_path: Path,
) -> None:
    root = tmp_path / ".onex_state"
    (root / "runs").mkdir(parents=True)
    root.chmod(0o775)
    (root / "runs").chmod(0o775)
    cli_delegate._make_private_dirs(root / "runs" / "run-1")
    assert _mode(root) == 0o700
    assert _mode(root / "runs") == 0o700
    assert _mode(root / "runs" / "run-1") == 0o700


def test_a_folder_the_user_does_not_own_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / ".onex_state"
    (root / "runs").mkdir(parents=True)
    root.chmod(0o775)
    monkeypatch.setattr(os, "getuid", lambda: root.stat().st_uid + 1)
    cli_delegate._make_private_dirs(root / "runs" / "run-1")
    assert _mode(root) == 0o775
