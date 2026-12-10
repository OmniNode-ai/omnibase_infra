# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26122: the pin folder check runs against real directories, with no stand-ins."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from omnibase_infra.nodes.node_setup_local_provision_effect.runtime_overlay_revision import (
    _ensure_pin_dir_writable,
)

pytestmark = pytest.mark.integration


def test_an_owned_folder_is_made_world_readable(tmp_path: Path) -> None:
    tmp_path.chmod(0o700)
    _ensure_pin_dir_writable(tmp_path)
    assert stat.S_IMODE(tmp_path.stat().st_mode) == 0o755


@pytest.mark.skipif(os.geteuid() == 0, reason="root can chmod and write any folder")
def test_a_folder_owned_by_another_user_that_is_unwritable_is_refused() -> None:
    folder = Path("/usr")
    with pytest.raises(PermissionError) as raised:
        _ensure_pin_dir_writable(folder)
    assert str(folder) in str(raised.value)
    assert f"uid {folder.stat().st_uid}" in str(raised.value)
