# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The stamp a dispatch carries when its omnimarket is a declared branch install
(OMN-27896).

The guard refuses an installed commit the canonical clone head does not hold.
A declared branch install is the one deliberate exception: a lane named a pull
request branch, the reconciler installed that branch's sha, and the declaration
carries an absolute expiry. The run proceeds, and this stamp says on stderr and
in the receipt that the build is not merged, which branch and ticket it came
from and when the declaration ends, so a result produced by it cannot later read
as the result of a merged build. Same shape and the same two consumers as
``ModelOmnimarketLagStamp``.

Every field is required: a stamp that can omit the expiry or the ticket reads,
a month later, like an install nobody declared.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from omnibase_infra.handlers.venv_atomic_install import dispatch_branch_install

__all__ = ["ModelOmnimarketBranchInstallStamp"]


@dataclass(frozen=True)
class ModelOmnimarketBranchInstallStamp:
    """One declared-branch-install verdict, and the line that states it."""

    installed_commit: str
    clone_head: str
    branch: str
    ticket: str
    until: str
    stamped_at: datetime

    @classmethod
    def resolve(
        cls, clone: Path, installed: str, clone_head: str, timeout: float
    ) -> ModelOmnimarketBranchInstallStamp | None:
        """The stamp when ``installed`` is the sha of the live declaration for
        the workspace that holds ``clone``, else ``None``.

        An expired, malformed or already-merged declaration is not live and a
        declaration for another sha does not cover this build, so each returns
        ``None`` and the caller refuses as it always did.
        """
        declared, _why = dispatch_branch_install.read_live(
            clone.parent, int(time.time()), timeout
        )
        if declared is None or declared.commit != installed:
            return None
        return cls(
            installed_commit=installed,
            clone_head=clone_head,
            branch=declared.branch,
            ticket=declared.ticket,
            until=declared.until,
            stamped_at=datetime.now(UTC),
        )

    @property
    def line(self) -> str:
        """The one structured line, emitted whenever this stamp is minted."""
        return (
            "drift_guard: "
            "mode=declared-branch-install "
            f"installed={self.installed_commit[:12]} "
            f"clone_head={self.clone_head[:12]} "
            f"branch={self.branch} "
            f"ticket={self.ticket} "
            f"until={self.until} "
            "verdict=proceed "
            "reason=installed_commit_is_a_live_declared_branch_install"
        )

    def as_receipt_fields(self) -> dict[str, object]:
        """The same facts, JSON-serializable, for a run receipt."""
        return {
            "mode": "declared-branch-install",
            "verdict": "proceed",
            "installed_commit": self.installed_commit,
            "clone_head": self.clone_head,
            "branch": self.branch,
            "ticket": self.ticket,
            "until": self.until,
            "stamped_at": self.stamped_at.isoformat(),
            "line": self.line,
        }
