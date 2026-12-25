# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A declared branch install, from the declaration to the guard and back (OMN-27896).

The real venv tool declares, the real reconciler script installs and reads the
pin, and the real drift guard decides, against a real git clone and its tracking
ref. Only the interpreter the venv reports and the install script are shims, as
in the unit suites. One walk of the whole life of a declaration: declared and
installed, accepted by both consumers, then expired and returned to the merged
build.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from omnibase_infra.cli import omnimarket_drift_guard as guard
from tests.scripts.test_reconcile_branch_install_omn27896 import (
    _EXIT_DRIFT,
    _EXIT_OK,
    _out,
    _Workspace,
)

pytestmark = pytest.mark.integration


def test_the_life_of_a_declared_branch_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _Workspace(tmp_path / "workspace")

    declared = ws.declare()
    assert declared.returncode == _EXIT_OK, _out(declared)
    assert ws.branch_tip in declared.stdout

    # The repair installs the declared sha, not the clone head.
    repaired = ws.run()
    assert ws.install_refs() == [ws.branch_tip], _out(repaired)

    # The venv now holds the branch build: the reconciler reads it as in sync...
    ws.set_installed(ws.branch_tip)
    checked = ws.run("--check")
    assert checked.returncode == _EXIT_OK, _out(checked)
    assert "declared branch install feature" in _out(checked)

    # ...and the guard lets the same build proceed, stamped.
    monkeypatch.setattr(guard, "installed_omnimarket_commit", lambda: ws.branch_tip)
    stamp = guard.check_omnimarket_drift(str(ws.root))
    assert isinstance(stamp, guard.ModelOmnimarketBranchInstallStamp)
    assert stamp.ticket == "OMN-27896"

    # At expiry both consumers fall back to the merged build.
    ws.write_declaration(ws.branch_tip, int(time.time()) - 5)
    expired = ws.run("--check")
    assert expired.returncode == _EXIT_DRIFT, _out(expired)
    with pytest.raises(guard.OmnimarketDriftError):
        guard.check_omnimarket_drift(str(ws.root))

    # The repair installs the clone head again and removes the declaration.
    ws.install_log.unlink()
    ws.run()
    assert ws.install_refs() == [ws.head]
    assert ws.declaration() is None
