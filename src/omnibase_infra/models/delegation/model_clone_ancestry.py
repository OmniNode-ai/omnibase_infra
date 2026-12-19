# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""How far an installed commit sits behind a clone head, read locally (OMN-27896).

Moved out of ``omnimarket_drift_guard.resolve_ancestor_lag`` unchanged in
behaviour so that file only shrinks (OMN-20304). ``None`` means "not a known
strict ancestor" and nothing more: a divergent commit, a commit the clone has
never heard of and any probe that could not be completed all return it, and the
caller refuses on all three. That collapse is deliberate: ``git merge-base
--is-ancestor`` exits non-zero both for "no" and for "no such object", and a
reading that told them apart in order to be lenient about one would be
inventing provenance it does not have. FAILS CLOSED on every error path. No
network I/O.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict

__all__ = ["ModelCloneAncestry", "ModelGitRun"]


class ModelGitRun(BaseModel):
    """How the probe runs git: a timeout and the environment it runs in."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    timeout: float
    env: dict[str, str]


class ModelCloneAncestry(BaseModel):
    """``installed`` is ``commits_behind`` commits behind ``clone_head``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    installed: str
    clone_head: str
    commits_behind: int

    @classmethod
    def probe(
        cls,
        clone: Path,
        installed: str,
        clone_head: str,
        run: ModelGitRun,
    ) -> ModelCloneAncestry | None:
        """The ancestry when ``installed`` is a strict ancestor of ``clone_head``."""
        try:
            ancestry = subprocess.run(
                [
                    "git",
                    "-C",
                    str(clone),
                    "merge-base",
                    "--is-ancestor",
                    installed,
                    clone_head,
                ],
                capture_output=True,
                text=True,
                timeout=run.timeout,
                env=run.env,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None
        if ancestry.returncode != 0:
            return None
        try:
            counted = subprocess.run(
                [
                    "git",
                    "-C",
                    str(clone),
                    "rev-list",
                    "--count",
                    f"{installed}..{clone_head}",
                ],
                capture_output=True,
                text=True,
                timeout=run.timeout,
                env=run.env,
                check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
            return None
        try:
            behind = int(counted.stdout.strip())
        except ValueError:
            return None
        if behind <= 0:
            # A zero count with a non-equal commit pair is incoherent: refuse
            # rather than stamp a lag of nothing, which would read as "at the tip".
            return None
        return cls(installed=installed, clone_head=clone_head, commits_behind=behind)
