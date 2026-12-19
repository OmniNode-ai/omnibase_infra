# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The drift guard lets a live DECLARED branch install proceed (OMN-27896).

THE DEFECT. The guard refuses an installed omnimarket commit that is neither the
clone head nor a strict ancestor of it, so a build that lives only on a pull
request branch (the ledger query cut on omnimarket#8174, run by the bus-binding
guard in the dispatch venvs) is refused as *ahead* of the clone. The plugin tree
has a declared branch installer; the dispatch venv had none.

WHAT IS PINNED. A declaration (branch, sha, ticket, absolute expiry) written by
the reconciler makes exactly that sha proceed, stamped. Any other state refuses
as before: no declaration, an expired one, one whose sha is not the installed
commit, and a malformed file. A declaration the clone head has caught up with is
retired, so the clone pin covers it.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from omnibase_infra.cli import omnimarket_drift_guard as guard
from omnibase_infra.handlers.venv_atomic_install import dispatch_branch_install as bi

pytestmark = pytest.mark.unit

_NOW = 1_797_681_600


def _git(cwd: Path, *args: str) -> str:
    env: Mapping[str, str] = {
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
        "HOME": str(cwd),
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_SYSTEM": "/dev/null",
    }
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
        env=dict(env),
        timeout=30,
    ).stdout.strip()


class _Workspace:
    """A clone at ``dev`` and a fetched-looking branch one commit ahead of it."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.clone = root / "omnimarket"
        self.clone.mkdir()
        _git(self.clone, "init", "-q", "-b", "dev")
        for n in range(2):
            self.commit(f"c{n}")
        self.head = _git(self.clone, "rev-parse", "HEAD")
        _git(self.clone, "checkout", "-q", "-b", "feature")
        self.branch_tip = self.commit("branch")
        _git(self.clone, "checkout", "-q", "dev")
        # What a fetch leaves: a tracking ref for the branch.
        _git(self.clone, "update-ref", "refs/remotes/origin/feature", self.branch_tip)

    def commit(self, text: str) -> str:
        (self.clone / "f.txt").write_text(text, encoding="utf-8")
        _git(self.clone, "add", "f.txt")
        _git(self.clone, "commit", "-q", "-m", text)
        return _git(self.clone, "rev-parse", "HEAD")

    def declare(
        self, hours: float = 2.0, at: int | None = None
    ) -> bi.BranchInstallDeclaration:
        stamp = int(time.time()) if at is None else at
        return bi.declare(
            self.root, bi.BranchInstallRequest("feature", hours, "OMN-27896"), stamp, 30
        )


@pytest.fixture
def ws(tmp_path: Path) -> _Workspace:
    return _Workspace(tmp_path)


def _installed(monkeypatch: pytest.MonkeyPatch, commit: str) -> None:
    monkeypatch.setattr(guard, "installed_omnimarket_commit", lambda: commit)


def test_a_live_declared_branch_install_proceeds_and_is_stamped(
    monkeypatch: pytest.MonkeyPatch, ws: _Workspace
) -> None:
    declared = ws.declare(hours=2.0)
    _installed(monkeypatch, ws.branch_tip)

    stamp = guard.check_omnimarket_drift(str(ws.root))

    assert isinstance(stamp, guard.ModelOmnimarketBranchInstallStamp)
    assert stamp.installed_commit == ws.branch_tip
    assert stamp.clone_head == ws.head
    assert stamp.branch == "feature"
    assert stamp.ticket == "OMN-27896"
    assert stamp.until == declared.until
    assert stamp.stamped_at.tzinfo is not None
    assert "mode=declared-branch-install" in stamp.line
    assert "OMN-27896" in stamp.line
    fields = stamp.as_receipt_fields()
    assert fields["mode"] == "declared-branch-install"
    json.dumps(fields)


def test_no_declaration_still_refuses_an_unmerged_build(
    monkeypatch: pytest.MonkeyPatch, ws: _Workspace
) -> None:
    _installed(monkeypatch, ws.branch_tip)
    with pytest.raises(guard.OmnimarketDriftError):
        guard.check_omnimarket_drift(str(ws.root))


def test_an_expired_declaration_refuses(
    monkeypatch: pytest.MonkeyPatch, ws: _Workspace
) -> None:
    ws.declare(hours=1.0, at=int(time.time()) - 3 * 3600)
    _installed(monkeypatch, ws.branch_tip)
    with pytest.raises(guard.OmnimarketDriftError):
        guard.check_omnimarket_drift(str(ws.root))


def test_a_declaration_for_another_commit_does_not_cover_this_build(
    monkeypatch: pytest.MonkeyPatch, ws: _Workspace
) -> None:
    ws.declare(hours=2.0)
    _git(ws.clone, "checkout", "-q", "feature")
    later = ws.commit("later")
    _git(ws.clone, "checkout", "-q", "dev")
    assert later != ws.branch_tip
    _installed(monkeypatch, later)
    with pytest.raises(guard.OmnimarketDriftError):
        guard.check_omnimarket_drift(str(ws.root))


def test_a_malformed_declaration_refuses(
    monkeypatch: pytest.MonkeyPatch, ws: _Workspace
) -> None:
    bi.declaration_path(ws.root).write_text("{not json", encoding="utf-8")
    _installed(monkeypatch, ws.branch_tip)
    with pytest.raises(guard.OmnimarketDriftError):
        guard.check_omnimarket_drift(str(ws.root))


def test_a_declaration_the_clone_head_has_caught_up_with_is_not_live(
    ws: _Workspace,
) -> None:
    ws.declare(hours=2.0)
    _git(ws.clone, "merge", "-q", "--ff-only", "feature")
    declaration, why = bi.read_live(ws.root, int(time.time()), 30)
    assert declaration is None
    assert why == "merged"


def test_declare_refuses_what_it_cannot_prove_and_writes_nothing(
    ws: _Workspace,
) -> None:
    with pytest.raises(bi.BranchInstallError):
        bi.declare(
            ws.root,
            bi.BranchInstallRequest("no-such-branch", 2.0, "OMN-27896"),
            _NOW,
            30,
        )
    with pytest.raises(bi.BranchInstallError):
        bi.declare(
            ws.root, bi.BranchInstallRequest("feature", 0, "OMN-27896"), _NOW, 30
        )
    with pytest.raises(bi.BranchInstallError):
        bi.declare(
            ws.root,
            bi.BranchInstallRequest("feature", bi.MAX_HOURS + 1, "OMN-27896"),
            _NOW,
            30,
        )
    with pytest.raises(bi.BranchInstallError):
        bi.declare(
            ws.root, bi.BranchInstallRequest("feature", 2.0, "not a ticket"), _NOW, 30
        )
    assert not bi.declaration_path(ws.root).exists()


def test_the_declaration_pins_the_sha_not_the_branch_name(ws: _Workspace) -> None:
    declared = ws.declare(hours=2.0)
    _git(ws.clone, "checkout", "-q", "feature")
    moved = ws.commit("later")
    _git(ws.clone, "update-ref", "refs/remotes/origin/feature", moved)
    _git(ws.clone, "checkout", "-q", "dev")
    live, _ = bi.read_live(ws.root, int(time.time()), 30)
    assert live is not None
    assert live.commit == declared.commit == ws.branch_tip != moved
