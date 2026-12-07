# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26620 Amendment 23 fixer f14, item 3: ``captures/`` and ``artifacts/`` are private.

The capture log (``node_delegate_skill_orchestrator-<run>.log``) can hold the prompt,
and the artifact store holds that log and the handler result. Failure mode caught:
either folder created 0775, or the capture log created 0664, under a umask of 002, so
another user on the machine reads the customer's prompts.
"""

from __future__ import annotations

import logging
import os
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest

from omnibase_infra.cli import receipt_mode

pytestmark = pytest.mark.unit


@pytest.fixture
def loose_umask() -> Iterator[None]:
    before = os.umask(0o002)
    try:
        yield
    finally:
        os.umask(before)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_the_capture_folder_and_log_are_this_users_only(
    tmp_path: Path, loose_umask: None
) -> None:
    state = tmp_path / ".onex_state"
    path = receipt_mode.capture_log_path(
        state, "node_delegate_skill_orchestrator", "r1"
    )
    root = logging.getLogger()
    kept = list(root.handlers)
    level = root.level
    try:
        handler = receipt_mode._configure_capture_logging(path, verbose=False)
        logging.getLogger("f14").warning("the prompt")
        receipt_mode._close_capture_logging(handler)
    finally:
        for each in list(root.handlers):
            root.removeHandler(each)
        for each in kept:
            root.addHandler(each)
        root.setLevel(level)
    assert "the prompt" in path.read_text(encoding="utf-8")  # the log was written
    assert _mode(path) == 0o600, oct(_mode(path))
    assert _mode(path.parent) == 0o700, oct(_mode(path.parent))
    assert _mode(state) == 0o700, oct(_mode(state))


def test_the_default_artifact_store_root_is_this_users_only(
    tmp_path: Path, loose_umask: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(receipt_mode.ARTIFACT_STORE_ROOT_ENV, "")
    state = tmp_path / ".onex_state"
    root = receipt_mode._resolve_artifact_store_root(state)
    assert root == (state / "artifacts").resolve()
    assert _mode(root) == 0o700, oct(_mode(root))
    assert _mode(state) == 0o700, oct(_mode(state))
