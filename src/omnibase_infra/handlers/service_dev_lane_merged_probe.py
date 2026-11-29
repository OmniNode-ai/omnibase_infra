# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The merge probe of the dev-lane branch installs (OMN-17427).

Split from the handler (OMN-19998) so the handler file only shrinks.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

from omnibase_infra.handlers.store_dev_lane_install import (
    DEFAULT_RUN,
    DOCKER_TIMEOUT_SECONDS,
    Runner,
)
from omnibase_infra.models.model_dev_lane_branch_install import (
    COMMIT_PATTERN,
    ModelDevLaneBranchInstall,
)
from omnibase_infra.models.model_dev_lane_compose_install import (
    ModelDevLaneComposeInstall,
)
from omnibase_infra.protocols.protocol_dev_lane_install_record import (
    ProtocolDevLaneInstallRecord,
)

#: ``None`` while the install's PR is not merged into what the lane runs;
#: otherwise the evidence, for the release line.
MergedProbe = Callable[[ProtocolDevLaneInstallRecord], str | None]
#: How many commits of a repository's dev branch are searched for a squash merge.
MERGE_SEARCH_DEPTH = 3000
DEV_BRANCH_REF = "origin/dev"


def git_merged_probe(
    clone_for: Callable[[str], Path | None],
    running_ref_for: Callable[[str], str | None],
    *,
    run: Runner | None = None,
    dev_ref: str = DEV_BRANCH_REF,
) -> MergedProbe:
    """Merged means the PR is on the dev branch and the lane's image already runs it.

    A squash merge leaves a commit whose subject ends ``(#<pr>)`` and never makes
    the branch head an ancestor, so both shapes are read. Anything unread (no
    clone, no running ref, a git error) keeps the install.
    """
    runner: Runner = run or DEFAULT_RUN

    def probe(
        install: ProtocolDevLaneInstallRecord,
    ) -> str | None:
        clone = clone_for(install.repo)
        running = running_ref_for(install.repo)
        if clone is None or not running:
            return None
        merge = _merge_commit(runner, clone, dev_ref, install)
        if merge is None:
            return None
        try:
            contained = runner(
                [
                    "git",
                    "-C",
                    str(clone),
                    "merge-base",
                    "--is-ancestor",
                    merge,
                    running,
                ],
                timeout=DOCKER_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if contained.returncode != 0:
            return None
        return (
            f"{install.label} merged as {merge[:12]} on {dev_ref}; the "
            f"running image carries it (build ref {running[:12]})"
        )

    return probe


def _merge_commit(
    runner: Runner,
    clone: Path,
    dev_ref: str,
    install: ProtocolDevLaneInstallRecord,
) -> str | None:
    suffix = f"(#{install.pr})"
    try:
        log = runner(
            [
                "git",
                "-C",
                str(clone),
                "log",
                f"-n{MERGE_SEARCH_DEPTH}",
                "--format=%H%x1f%s",
                dev_ref,
            ],
            timeout=DOCKER_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if install.pr is not None and log.returncode == 0:
        for line in log.stdout.splitlines():
            sha, _, subject = line.partition("\x1f")
            if COMMIT_PATTERN.match(sha) and subject.rstrip().endswith(suffix):
                return sha
    try:
        ancestor = runner(
            [
                "git",
                "-C",
                str(clone),
                "merge-base",
                "--is-ancestor",
                install.head,
                dev_ref,
            ],
            timeout=DOCKER_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return install.head if ancestor.returncode == 0 else None
