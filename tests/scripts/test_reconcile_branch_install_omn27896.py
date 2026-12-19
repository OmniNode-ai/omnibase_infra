# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The venv reconciler accepts a declared branch install with an expiry (OMN-27896).

THE DEFECT. ``reconcile-workspace-venvs.sh`` pins the dispatch venv's omnimarket
to the clone head and calls any other commit drift, so an unmerged build cannot
be installed there. The plugin tree's ``install-tree --branch`` has no
counterpart for this venv.

WHAT IS PINNED, through the real script:

* ``--install-branch`` resolves ``origin/<branch>`` in the omnimarket clone (it
  fetches nothing), installs THAT sha, and writes the declaration with its
  expiry;
* while the declaration is live, ``--check`` reads IN_SYNC for a venv at the
  declared sha and names the declaration;
* the same venv with no declaration is DRIFT, so nothing but the declaration
  admits it;
* an expired declaration is not honoured: the repair installs the clone head and
  removes the file;
* a branch the clone has no tracking ref for installs nothing and declares
  nothing; ``--check`` and ``--proven`` refuse the flag.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "reconcile-workspace-venvs.sh"
_DECLARATION = ".onex-dispatch-branch-install.json"

_EXIT_OK = 0
_EXIT_DRIFT = 1
_TOOL = (
    _REPO_ROOT
    / "src"
    / "omnibase_infra"
    / "nodes"
    / "node_venv_atomic_install"
    / "runtime_venv_atomic_install.py"
)


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
        env=scrub_git_location_env(),
    ).stdout.strip()


def _commit(repo: Path, text: str) -> str:
    (repo / "f.txt").write_text(text, encoding="utf-8")
    _git("add", "f.txt", cwd=repo)
    _git("commit", "--quiet", "-m", text, cwd=repo)
    return _git("rev-parse", "HEAD", cwd=repo)


def _fake_python(venv: Path, installed: str) -> None:
    (venv / "bin").mkdir(parents=True, exist_ok=True)
    python = venv / "bin" / "python"
    python.write_text(
        "#!/usr/bin/env bash\n"
        "cat >/dev/null 2>&1 || true\n"
        f"printf '%s\\n' '{installed}'\n",
        encoding="utf-8",
    )
    python.chmod(0o755)


class _Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True)
        self.clone = root / "omnimarket"
        self.clone.mkdir()
        _git("init", "--quiet", "-b", "dev", cwd=self.clone)
        _git("config", "user.email", "t@example.invalid", cwd=self.clone)
        _git("config", "user.name", "T", cwd=self.clone)
        self.head = _commit(self.clone, "one")
        _git("checkout", "--quiet", "-b", "feature", cwd=self.clone)
        self.branch_tip = _commit(self.clone, "branch")
        _git("checkout", "--quiet", "dev", cwd=self.clone)
        _git(
            "update-ref",
            "refs/remotes/origin/feature",
            self.branch_tip,
            cwd=self.clone,
        )

        self.infra = root / "omnibase_infra"
        (self.infra / "scripts").mkdir(parents=True)
        (self.infra / "uv.lock").write_text("lock-v1\n", encoding="utf-8")
        self.install_script = self.infra / "scripts" / "install-node-skill-package.sh"
        self.install_script.write_text(
            "#!/usr/bin/env bash\n"
            'printf "%s\\n" "${OMNIMARKET_REF:-<unset>}" >> "$INSTALL_SHIM_LOG"\n'
            "exit 0\n",
            encoding="utf-8",
        )
        self.install_script.chmod(0o755)

        self.omniclaude = root / "omniclaude"
        self.omniclaude.mkdir()
        (self.omniclaude / "uv.lock").write_text("c\n", encoding="utf-8")
        _fake_python(self.omniclaude / ".venv", "")

        self.dispatch_venv = root / ".onex-dispatch-venv"
        self.brew_python = root / "fakebrew" / "bin" / "python3.13"
        self.brew_python.parent.mkdir(parents=True)
        self.brew_python.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        self.brew_python.chmod(0o755)
        self.set_installed(self.head)
        _fake_python(self.infra / ".venv", "")

        self.bin_dir = root / "shimbin"
        self.bin_dir.mkdir()
        uv = self.bin_dir / "uv"
        uv.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        uv.chmod(0o755)
        self.install_log = root / "install.log"

    def set_installed(self, commit: str) -> None:
        _fake_python(self.dispatch_venv, commit)
        (self.dispatch_venv / "pyvenv.cfg").write_text(
            f"home = {self.brew_python.parent}\n", encoding="utf-8"
        )

    def declaration(self) -> dict[str, object] | None:
        path = self.root / _DECLARATION
        if not path.exists():
            return None
        loaded: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
        return loaded

    def write_declaration(self, commit: str, until_epoch: int) -> None:
        (self.root / _DECLARATION).write_text(
            json.dumps(
                {
                    "schema": "onex.dispatch.branch_install.v1",
                    "repo": "omnimarket",
                    "branch": "feature",
                    "commit": commit,
                    "ticket": "OMN-27896",
                    "declared_at": "2026-12-19T00:00:00Z",
                    "until": "2026-12-19T02:00:00Z",
                    "until_epoch": until_epoch,
                }
            ),
            encoding="utf-8",
        )

    def declare(
        self, branch: str = "feature", hours: str = "2", ticket: str = "OMN-27896"
    ) -> subprocess.CompletedProcess[str]:
        """Declare through the venv tool, the way a lane does."""
        return subprocess.run(
            [
                "python3",
                str(_TOOL),
                "branch-install-declare",
                "--workspace-root",
                str(self.root),
                "--branch",
                branch,
                "--hours",
                hours,
                "--ticket",
                ticket,
                "--git-timeout",
                "30",
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = {
            **os.environ,
            "OMNIBASE_PATH": str(self.root),
            "PATH": f"{self.bin_dir}:{os.environ['PATH']}",
            "INSTALL_SHIM_LOG": str(self.install_log),
            "ONEX_RECONCILE_INSTALL_SCRIPT": str(self.install_script),
            "CLAUDE_PLUGIN_DATA": str(self.root / "no-such-plugin-data"),
            "ONEX_DISPATCH_BASE_PYTHON": str(self.brew_python),
        }
        return subprocess.run(
            ["bash", str(_SCRIPT), *args],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    def install_refs(self) -> list[str]:
        if not self.install_log.exists():
            return []
        return [
            line
            for line in self.install_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


@pytest.fixture
def ws(tmp_path: Path) -> _Workspace:
    return _Workspace(tmp_path / "workspace")


def _out(result: subprocess.CompletedProcess[str]) -> str:
    return result.stdout + result.stderr


def test_a_venv_at_an_unmerged_sha_is_drift_without_a_declaration(
    ws: _Workspace,
) -> None:
    ws.set_installed(ws.branch_tip)
    result = ws.run("--check")
    assert result.returncode == _EXIT_DRIFT, _out(result)
    assert "verdict: DRIFT" in _out(result)


def test_a_live_declaration_makes_the_declared_sha_the_pin(ws: _Workspace) -> None:
    ws.set_installed(ws.branch_tip)
    ws.write_declaration(ws.branch_tip, int(time.time()) + 3600)
    result = ws.run("--check")
    assert result.returncode == _EXIT_OK, _out(result)
    assert "verdict: IN_SYNC" in _out(result)
    assert "declared branch install feature" in _out(result)
    assert ws.branch_tip[:12] in _out(result)


def test_a_live_declaration_with_the_venv_at_the_clone_head_is_drift(
    ws: _Workspace,
) -> None:
    ws.write_declaration(ws.branch_tip, int(time.time()) + 3600)
    result = ws.run("--check")
    assert result.returncode == _EXIT_DRIFT, _out(result)
    assert "declared branch install" in _out(result)


def test_a_declared_branch_install_is_installed_by_the_repair_with_its_expiry(
    ws: _Workspace,
) -> None:
    declared = ws.declare()
    assert declared.returncode == _EXIT_OK, _out(declared)
    result = ws.run()
    assert ws.install_refs() == [ws.branch_tip], _out(result)
    record = ws.declaration()
    assert record is not None
    assert record["commit"] == ws.branch_tip
    assert record["branch"] == "feature"
    assert record["ticket"] == "OMN-27896"
    until = record["until_epoch"]
    assert isinstance(until, int)
    assert 7000 < until - int(time.time()) <= 7200


def test_an_expired_declaration_is_not_honoured_and_is_removed_by_repair(
    ws: _Workspace,
) -> None:
    ws.set_installed(ws.branch_tip)
    ws.write_declaration(ws.branch_tip, int(time.time()) - 5)
    check = ws.run("--check")
    assert check.returncode == _EXIT_DRIFT, _out(check)
    assert "expired" in _out(check)

    result = ws.run()
    assert ws.install_refs() == [ws.head], _out(result)
    assert ws.declaration() is None


def test_a_live_declaration_is_kept_by_a_plain_repair_and_pins_its_sha(
    ws: _Workspace,
) -> None:
    ws.set_installed(ws.head)
    ws.write_declaration(ws.branch_tip, int(time.time()) + 3600)
    result = ws.run()
    assert ws.install_refs() == [ws.branch_tip], _out(result)
    assert ws.declaration() is not None


def test_a_branch_the_clone_has_no_ref_for_declares_nothing(ws: _Workspace) -> None:
    declared = ws.declare(branch="ghost")
    assert declared.returncode != _EXIT_OK, _out(declared)
    assert ws.declaration() is None
    ws.run()
    assert ws.install_refs() == []


@pytest.mark.parametrize("hours", ["0", "49", "-1"])
def test_the_expiry_is_bounded(ws: _Workspace, hours: str) -> None:
    declared = ws.declare(hours=hours)
    assert declared.returncode != _EXIT_OK, _out(declared)
    assert ws.declaration() is None


def test_check_never_removes_an_expired_declaration(ws: _Workspace) -> None:
    ws.write_declaration(ws.branch_tip, int(time.time()) - 5)
    ws.run("--check")
    assert ws.declaration() is not None
