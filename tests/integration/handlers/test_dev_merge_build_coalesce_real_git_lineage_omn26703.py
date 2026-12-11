# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A build pinned before the merge does not coalesce its request, on real git lineage (OMN-26703).

The carrying shas come from the runtime reader's own git read of a real clone, and the
decision from the real handler: the older build never carries the merge, a descendant does.
"""

from __future__ import annotations

import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_infra.handlers.handler_dev_merge_build_overdue import (
    HandlerDevMergeBuildOverdue,
)
from omnibase_infra.models.model_overdue_dev_merge_build_request import (
    ModelOverdueDevMergeBuildRequest,
)
from omnibase_infra.nodes.node_deploy_job_reading_effect import (
    runtime_deploy_job_reading as caller,
)

pytestmark = pytest.mark.integration


def _git(path: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(path), *args],
        check=True,
        capture_output=True,
        text=True,
        env=scrub_git_location_env(dict(os.environ)),
    ).stdout.strip()


def _commit(path: Path, name: str) -> str:
    (path / name).write_text("x\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", name)
    return _git(path, "rev-parse", "HEAD")


def _decide(
    merge: str, merged_at: str, jobs: list[dict[str, str]], carrying: tuple[str, ...]
) -> tuple[str, str]:
    decision = HandlerDevMergeBuildOverdue().handle(
        ModelOverdueDevMergeBuildRequest.model_validate(
            {
                "repository": "omnibase_infra",
                "merge_sha": merge,
                "merged_at": merged_at,
                "runtime_class": "RUNTIME",
                "now": "2026-12-02T05:58:27Z",
                "window_seconds": 3600,
                "coalesce_seconds": 3600,
                "jobs": jobs,
                "descendant_shas": list(carrying),
            }
        )
    )
    return decision.outcome, decision.reason


def _job(built: str) -> dict[str, str]:
    return {
        "job_id": "fb1f1ef0-177e-564a-9a69-0d5c23beef5a",
        "runtime_lane": "dev",
        "accepted_at": "2026-12-02T05:05:11Z",
        "status": "success",
        "git_ref": built,
        "requested_by": "agent/overdue-dev-merge-build",
        "built_sha": built,
    }


def test_older_build_does_not_coalesce_and_descendant_does(tmp_path: Path) -> None:
    repo = tmp_path / "omnibase_infra"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    older = _commit(repo, "older")
    merge = _commit(repo, "merge")
    newer = _commit(repo, "newer")
    merged_at = datetime(2026, 12, 2, 4, 44, 38, tzinfo=UTC)

    def carrying(built: str) -> tuple[str, ...]:
        return caller._carrying_shas(
            "omnibase_infra",
            repo,
            (merge, merged_at),
            (SimpleNamespace(built_sha=built),),
            30.0,
        )

    assert carrying(older) == ()
    assert carrying(newer) == (newer,)
    assert _decide(merge, "2026-12-02T04:44:38Z", [_job(older)], carrying(older)) == (
        "REQUEST",
        "overdue_no_build",
    )
    assert _decide(merge, "2026-12-02T04:44:38Z", [_job(newer)], carrying(newer)) == (
        "SATISFIED",
        "built_by_job",
    )
