# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A declared, expiring branch install of omnimarket in the dispatch venv (OMN-27896).

The reconciler pins the dispatch venv to the canonical omnimarket clone's HEAD
(OMN-16366) and the CLI drift guard refuses any installed commit that is not the
clone head or a strict ancestor of it. A build that has not merged is therefore
refused as *ahead* of the clone, so a fix that lives only on a pull request
branch (the ledger query cut on omnimarket#8174, run by the bus-binding guard in
the dispatch venvs) could not be installed there before its merge, and every
declared installer that exists for the plugin tree (``install-tree --branch``)
has no counterpart for this venv.

This module is that counterpart. A declaration is one JSON file beside the
workspace floor::

    $OMNI_HOME/.onex-dispatch-branch-install.json

It names the branch, the commit the branch tip resolved to in the clone at
declaration time, the ticket, and an absolute expiry. Three properties are
deliberate:

* The commit is the sha, not the branch name. A branch that moves later does
  not move the install; the next declaration does.
* A declaration is *live* only while it has not expired and its commit is not
  already reachable from the clone HEAD (the clone has caught up, so the clone
  pin covers it). A malformed or unreadable file is not live. Every other state
  falls back to the clone HEAD, which is the pre-existing behaviour, so a lost
  or stale declaration can only ever return the venv to the merged build.
* Nothing here fetches. The branch tip is read as ``refs/remotes/origin/<branch>``
  as last fetched, and the commit object has to be present in the clone.

The module imports nothing from the package: ``runtime_venv_atomic_install.py``
loads it by path under whatever interpreter repairs the venv, and the CLI drift
guard imports it for the read side.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DECLARATION_NAME",
    "MAX_HOURS",
    "BranchInstallDeclaration",
    "BranchInstallError",
    "BranchInstallRequest",
    "declare",
    "declaration_path",
    "pin",
    "read_live",
    "retire",
]

DECLARATION_NAME = ".onex-dispatch-branch-install.json"
_SCHEMA = "dispatch-branch-install-v1"
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_SHA = re.compile(r"^[0-9a-f]{40}$")
_BRANCH = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$")
_TICKET = re.compile(r"^[A-Z]{2,10}-[0-9]{1,7}$")

#: The longest a declaration may run. A branch install is a bridge to a merge,
#: not a place to live, and the cap makes forgetting one cost at most two days.
MAX_HOURS = 48

# git exports these into hook environments and they override ``git -C``.
_GIT_LOCATION_ENV = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_DIR",
        "GIT_INDEX_FILE",
        "GIT_NAMESPACE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_PREFIX",
        "GIT_WORK_TREE",
    }
)


class BranchInstallError(ValueError):
    """A declaration that cannot be made, with the reason in the message."""


@dataclass(frozen=True)
class BranchInstallRequest:
    """What a lane asks to have declared: a branch, for N hours, under a ticket."""

    branch: str
    hours: float
    ticket: str


@dataclass(frozen=True)
class BranchInstallDeclaration:
    """One live declaration."""

    branch: str
    commit: str
    ticket: str
    declared_at: str
    until: str
    until_epoch: int

    def as_receipt_fields(self) -> dict[str, object]:
        """The facts a run receipt carries for a branch-install run."""
        return {
            "mode": "declared-branch-install",
            "verdict": "proceed",
            "branch": self.branch,
            "commit": self.commit,
            "ticket": self.ticket,
            "declared_at": self.declared_at,
            "until": self.until,
        }


def declaration_path(workspace: Path) -> Path:
    """Where the declaration lives for a workspace."""
    return Path(workspace) / DECLARATION_NAME


def _git(
    clone: Path, timeout: float | None, *args: str
) -> subprocess.CompletedProcess[str] | None:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_LOCATION_ENV}
    try:
        return subprocess.run(
            ["git", "-C", str(clone), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None


def _clone(workspace: Path) -> Path:
    return Path(workspace) / "omnimarket"


def _clone_head(clone: Path, timeout: float | None) -> str | None:
    done = _git(clone, timeout, "rev-parse", "HEAD")
    if done is None or done.returncode != 0:
        return None
    head = done.stdout.strip()
    return head if _SHA.match(head) else None


def _reachable_from_head(clone: Path, commit: str, timeout: float | None) -> bool:
    """True when no commit of ``commit``'s line is missing from the clone HEAD.

    Read as ``rev-list --count HEAD..<commit>`` == 0, the way the reconciler
    reads ancestry (the clone privilege gate matches the ``merge`` verb). An
    unanswerable question is not "reachable": the declaration then stays live
    until it expires, which is the bounded outcome.
    """
    head = _clone_head(clone, timeout)
    if head is None:
        return False
    done = _git(clone, timeout, "rev-list", "--count", f"{head}..{commit}")
    if done is None or done.returncode != 0:
        return False
    return done.stdout.strip() == "0"


def declare(
    workspace: Path,
    request: BranchInstallRequest,
    now: int,
    timeout: float | None,
) -> BranchInstallDeclaration:
    """Resolve ``origin/<branch>`` in the clone and write the declaration.

    Raises :class:`BranchInstallError` when the branch name, hours or ticket
    are malformed, the tracking ref is absent, or the commit object is not in
    the clone. Nothing is written on a refusal.
    """
    branch, hours, ticket = request.branch, request.hours, request.ticket
    if not _BRANCH.match(branch) or ".." in branch:
        raise BranchInstallError(f"not a branch name: {branch!r}")
    if not _TICKET.match(ticket):
        raise BranchInstallError(f"not a ticket id: {ticket!r}")
    if not 0 < hours <= MAX_HOURS:
        raise BranchInstallError(
            f"hours must be above 0 and at most {MAX_HOURS}, got {hours}"
        )
    clone = _clone(workspace)
    resolved = _git(
        clone,
        timeout,
        "rev-parse",
        "--verify",
        "--quiet",
        f"refs/remotes/origin/{branch}",
    )
    commit = resolved.stdout.strip() if resolved is not None else ""
    if resolved is None or resolved.returncode != 0 or not _SHA.match(commit):
        raise BranchInstallError(
            f"origin/{branch} is not a tracking ref in {clone} (this never fetches; "
            "refresh the clone's refs first)"
        )
    present = _git(clone, timeout, "cat-file", "-e", f"{commit}^{{commit}}")
    if present is None or present.returncode != 0:
        raise BranchInstallError(f"commit {commit} is absent from {clone}")

    until_epoch = int(now) + int(hours * 3600)
    declared_at = time.strftime(_TIME_FORMAT, time.gmtime(int(now)))
    until = time.strftime(_TIME_FORMAT, time.gmtime(until_epoch))
    record = {
        "schema": _SCHEMA,
        "repo": "omnimarket",
        "branch": branch,
        "commit": commit,
        "ticket": ticket,
        "declared_at": declared_at,
        "until": until,
        "until_epoch": until_epoch,
    }
    path = declaration_path(workspace)
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)
    return BranchInstallDeclaration(
        branch=branch,
        commit=commit,
        ticket=ticket,
        declared_at=declared_at,
        until=until,
        until_epoch=until_epoch,
    )


def _load(workspace: Path) -> tuple[BranchInstallDeclaration | None, str]:
    """The parsed declaration, or ``None`` and the reason there is none."""
    path = declaration_path(workspace)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, "absent"
    except OSError as exc:
        return None, f"unreadable ({exc})"
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("schema") != _SCHEMA:
            raise ValueError("schema")
        commit = data["commit"]
        until_epoch = data["until_epoch"]
        if not isinstance(commit, str) or not _SHA.match(commit):
            raise ValueError("commit")
        if isinstance(until_epoch, bool) or not isinstance(until_epoch, int):
            raise ValueError("until_epoch")
        return (
            BranchInstallDeclaration(
                branch=str(data["branch"]),
                commit=commit,
                ticket=str(data["ticket"]),
                declared_at=str(data["declared_at"]),
                until=str(data["until"]),
                until_epoch=until_epoch,
            ),
            "",
        )
    except (ValueError, KeyError, TypeError):
        return None, "malformed"


def read_live(
    workspace: Path, now: int, timeout: float | None
) -> tuple[BranchInstallDeclaration | None, str]:
    """The live declaration, or ``None`` and why there is none.

    The reason is one of ``absent``, ``unreadable (...)``, ``malformed``,
    ``expired`` or ``merged`` (the clone HEAD already holds the commit).
    """
    declaration, reason = _load(workspace)
    if declaration is None:
        return None, reason
    if int(now) >= declaration.until_epoch:
        return None, "expired"
    if _reachable_from_head(_clone(workspace), declaration.commit, timeout):
        return None, "merged"
    return declaration, ""


def retire(workspace: Path) -> bool:
    """Remove the declaration file. True when one was removed."""
    try:
        declaration_path(workspace).unlink()
    except FileNotFoundError:
        return False
    return True


def pin(workspace: Path, now: int, timeout: float | None) -> str:
    """The commit the dispatch venv is pinned to: the live declaration's sha, else
    the clone HEAD. Empty when neither can be read."""
    declaration, _reason = read_live(workspace, now, timeout)
    if declaration is not None:
        return declaration.commit
    return _clone_head(_clone(workspace), timeout) or ""
