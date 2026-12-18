# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27865: a job's work folder is removed when the job ends.

runner-job-started.sh has always reset the workspace BEFORE a job. Nothing removed it AFTER, so every runner kept its last job's
checkouts (and every sibling checkout) on disk: 5 to 26 GiB of `_work` per runner on h053 and h051, read 2026-12-18. The same
file now has a post-job phase, selected by ONEX_RUNNER_HOOK_PHASE=completed (the entrypoint writes the wrapper the runner runs as
its job-completed hook). These tests run the real script against a scratch runner home.

A job that finished is never failed by its own tidy-up, so every case below ends exit 0, including the refusals.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOK_SCRIPT = REPO_ROOT / "docker" / "runners" / "runner-job-started.sh"
ENTRYPOINT = REPO_ROOT / "docker" / "runners" / "entrypoint.sh"


def _has_gnu_realpath_m() -> bool:
    try:
        result = subprocess.run(
            ["realpath", "-m", "."],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except OSError:
        return False
    return result.returncode == 0


needs_gnu = pytest.mark.skipif(
    not _has_gnu_realpath_m(),
    reason="the hook needs GNU `realpath -m` (the runner image and Linux CI have it)",
)

pytestmark = pytest.mark.unit


def _run_completed(
    runner_home: Path, *, work_dir: str | None = None
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["RUNNER_HOME"] = str(runner_home)
    env["ONEX_RUNNER_HOOK_PHASE"] = "completed"
    if work_dir is not None:
        env["RUNNER_WORK_DIR"] = work_dir
    return subprocess.run(
        ["bash", str(HOOK_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _populate(runner_home: Path) -> Path:
    work = runner_home / "_work"
    for name in (
        "omnibase_infra/omnibase_infra",
        "sibling_checkout",
        "second_sibling",
        ".uv-cache-stale",
        "_tool/Python/3.12.10",
        "_actions/actions/checkout",
        "_temp/_runner_file_commands",
        "_PipelineMapping",
        ".pnpm-store/v3",
    ):
        (work / name).mkdir(parents=True)
    (work / "omnibase_infra" / "omnibase_infra" / "build.log").write_text("x" * 4096)
    return work


@needs_gnu
def test_every_checkout_is_removed_and_the_runner_state_is_kept(tmp_path: Path) -> None:
    runner_home = tmp_path / "actions-runner"
    work = _populate(runner_home)

    result = _run_completed(runner_home)

    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in work.iterdir()) == [
        ".pnpm-store",
        "_PipelineMapping",
        "_actions",
        "_temp",
        "_tool",
    ]
    assert (work / "_tool" / "Python" / "3.12.10").is_dir()
    assert "Removed 4 entries" in result.stdout


@needs_gnu
def test_an_empty_work_folder_is_a_clean_pass(tmp_path: Path) -> None:
    runner_home = tmp_path / "actions-runner"
    (runner_home / "_work").mkdir(parents=True)

    result = _run_completed(runner_home)

    assert result.returncode == 0, result.stderr
    assert "Removed 0 entries" in result.stdout


@needs_gnu
def test_a_work_folder_outside_the_runner_home_is_refused_and_untouched(
    tmp_path: Path,
) -> None:
    runner_home = tmp_path / "actions-runner"
    runner_home.mkdir()
    outside = tmp_path / "elsewhere"
    (outside / "keep_me").mkdir(parents=True)

    result = _run_completed(runner_home, work_dir="../elsewhere")

    assert result.returncode == 0, result.stderr
    assert "Refusing to clean" in result.stderr
    assert (outside / "keep_me").is_dir()


@needs_gnu
def test_the_runner_home_itself_is_never_the_work_folder(tmp_path: Path) -> None:
    runner_home = tmp_path / "actions-runner"
    (runner_home / "config.sh").parent.mkdir(parents=True)
    (runner_home / "config.sh").write_text("#!/bin/sh\n")

    result = _run_completed(runner_home, work_dir=".")

    assert result.returncode == 0, result.stderr
    assert "Refusing to clean" in result.stderr
    assert (runner_home / "config.sh").is_file()


@needs_gnu
@pytest.mark.skipif(os.geteuid() == 0, reason="root can remove a read-only tree")
def test_an_entry_that_cannot_be_removed_is_reported_and_never_fails_the_job(
    tmp_path: Path,
) -> None:
    runner_home = tmp_path / "actions-runner"
    work = _populate(runner_home)
    locked = work / "locked_checkout"
    (locked / "inner").mkdir(parents=True)
    (locked / "inner" / "file").write_text("x")
    locked.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        result = _run_completed(runner_home)
    finally:
        locked.chmod(stat.S_IRWXU)

    assert result.returncode == 0, result.stderr
    assert "Could not remove" in result.stderr
    assert not (work / "sibling_checkout").exists()


def test_the_started_phase_is_not_selected_without_the_variable() -> None:
    text = HOOK_SCRIPT.read_text(encoding="utf-8")
    assert 'if [[ "${ONEX_RUNNER_HOOK_PHASE:-}" == "completed" ]]; then' in text
    # The post-job phase runs before the pre-job main body, so a completed hook never runs a gate, a mirror seed or a reset.
    assert text.index("ONEX_RUNNER_HOOK_PHASE:-}") < text.index(
        "runner_tmp_reap || true"
    )


def test_the_entrypoint_wires_the_wrapper_only_for_a_pool_that_asks() -> None:
    text = ENTRYPOINT.read_text(encoding="utf-8")
    assert 'if [[ "${RUNNER_CLEAN_WORK_AFTER_JOB:-0}" == "1"' in text
    assert (
        "ONEX_RUNNER_HOOK_PHASE=completed exec /opt/onex-runner-hooks/runner-job-started.sh"
        in text
    )
    assert (
        "export ACTIONS_RUNNER_HOOK_JOB_COMPLETED=/usr/local/bin/runner-job-completed.sh"
        in text
    )
