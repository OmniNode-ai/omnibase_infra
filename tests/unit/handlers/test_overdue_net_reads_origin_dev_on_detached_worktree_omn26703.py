# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The overdue net reads dev merges from origin/dev, which a detached build worktree has (OMN-26703).

THE FAILURE (2026-12-02): omnimarket#6896 merged 01:26Z and was deferred past its deadline.
The deploy agent builds from a detached worktree; ``git rev-parse @{upstream}`` fails there
(no upstream), so the dev head read as unread and the overdue net never fired for
omnibase_infra merges. ``origin/dev`` exists in a detached worktree of the same clone.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_infra.nodes.node_deploy_job_reading_effect import (
    runtime_deploy_job_reading as caller,
)
from omnibase_infra.nodes.node_dev_roll_events_effect import runtime_dev_roll_events


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=scrub_git_location_env(os.environ),
    ).stdout.strip()


def _detached_clone(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "clone"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "dev")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("x")
    _git(repo, "add", "src/a.py")
    _git(repo, "commit", "-q", "-m", "merge (#1)")
    sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/dev", sha)
    _git(repo, "checkout", "-q", "--detach", sha)
    return repo, sha


def test_the_tracked_head_of_a_detached_worktree_is_origin_dev(tmp_path: Path) -> None:
    repo, sha = _detached_clone(tmp_path)

    assert caller._tracked_head(repo, 30.0) == sha


def test_the_roll_events_merge_read_names_the_merge_on_a_detached_worktree(
    tmp_path: Path,
) -> None:
    repo, _sha = _detached_clone(tmp_path)
    since = runtime_dev_roll_events.datetime.fromtimestamp(
        0, tz=runtime_dev_roll_events.UTC
    )

    merged = runtime_dev_roll_events.read_runtime_merge(
        repo, runtime_dev_roll_events.DEV_HEAD_REF, since
    )

    assert merged is not None


def _policy(prefixes: str) -> object:
    from omnibase_infra.models.model_dev_recreate_policy import ModelDevRecreatePolicy

    env: dict[str, str] = {}
    for line in (
        (Path(__file__).parents[3] / "docker" / "runtime-policy.env")
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        key, sep, value = line.partition("=")
        if sep and not key.startswith("#"):
            env[key] = value
    env["DEV_RECREATE_PINNED_FIX_REQUESTER_PREFIXES"] = prefixes
    env["DEV_RECREATE_RELEASED_REQUESTER_PREFIXES"] = ""
    return ModelDevRecreatePolicy.from_env(env)


def _ask(policy: object, requester: str) -> object:
    from datetime import UTC, datetime

    from omnibase_infra.handlers.dev_recreate_window.handler_dev_recreate_window import (
        HandlerDevRecreateWindow,
    )
    from omnibase_infra.models.model_dev_recreate_request import (
        ModelDevRecreateRequest,
    )

    return HandlerDevRecreateWindow().handle(
        ModelDevRecreateRequest(
            policy=policy,
            now=datetime(2026, 12, 2, 2, 34, tzinfo=UTC),
            requested_by=requester,
            last_recreate_at=None,
        )
    )


def test_an_overdue_request_is_admitted_outside_the_hourly_window() -> None:
    """Known good: the declared policy admits the overdue requester at 02:34Z."""
    from omnibase_infra.enums.enum_dev_recreate_verdict import EnumDevRecreateVerdict

    declared = _policy(",".join(_declared_prefixes()))
    assert (
        _ask(declared, "agent/overdue-dev-merge-build").verdict
        is EnumDevRecreateVerdict.RECREATE
    )


def _declared_prefixes() -> list[str]:
    prefixes: list[str] = []
    for line in (
        (Path(__file__).parents[3] / "docker" / "runtime-policy.env")
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        key, _, value = line.partition("=")
        if key in (
            "DEV_RECREATE_PINNED_FIX_REQUESTER_PREFIXES",
            "DEV_RECREATE_RELEASED_REQUESTER_PREFIXES",
        ):
            prefixes.extend(value.split(","))
    if prefixes:
        return prefixes
    raise AssertionError("no pinned prefixes declared")


def test_the_base_policy_holds_the_overdue_request_window_missed() -> None:
    """Known bad: without the overdue prefix the same ask is held window_missed."""
    from omnibase_infra.enums.enum_dev_recreate_reason import EnumDevRecreateReason

    base = _policy("operator/pinned-fix/,agent/merge-restore")
    decision = _ask(base, "agent/overdue-dev-merge-build")
    assert decision.reason is EnumDevRecreateReason.WINDOW_MISSED
