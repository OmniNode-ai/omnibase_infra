# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The pin writer tolerates a pin folder it cannot chmod but can write (OMN-26122).

A docker bind mount created the folder root-owned before the agent first wrote it; the
unconditional ``chmod`` raised ``PermissionError`` and ``pins.json`` was never written.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from deploy_agent.executor import load_dev_boot_guard

pytestmark = [pytest.mark.unit, pytest.mark.product_clone_pin]

MODULE = "nodes.node_setup_local_provision_effect.runtime_overlay_revision"


def _deny_chmod(monkeypatch: pytest.MonkeyPatch) -> None:
    real = Path.chmod

    def refuse(self: Path, mode: int, **kwargs: bool) -> None:
        if self.is_dir():
            raise PermissionError(1, "Operation not permitted", str(self))
        real(self, mode, **kwargs)

    monkeypatch.setattr(Path, "chmod", refuse)


def test_a_writable_folder_the_agent_cannot_chmod_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_dev_boot_guard(MODULE)
    _deny_chmod(monkeypatch)
    module._ensure_pin_dir_writable(tmp_path)


def test_an_unwritable_folder_fails_loud_with_path_and_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_dev_boot_guard(MODULE)
    _deny_chmod(monkeypatch)
    monkeypatch.setattr(os, "access", lambda *a, **k: False)
    with pytest.raises(PermissionError) as raised:
        module._ensure_pin_dir_writable(tmp_path)
    text = str(raised.value)
    assert str(tmp_path) in text
    assert f"uid {tmp_path.stat().st_uid}" in text


def test_the_writer_writes_pins_into_a_folder_it_cannot_chmod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deploy_agent import executor as executor_mod

    module = load_dev_boot_guard(MODULE)
    monkeypatch.setattr(executor_mod, "WORKSPACE_ROOT", str(tmp_path))
    _deny_chmod(monkeypatch)
    written = module.write_product_clone_pins(executor_mod)
    assert written.is_file()
