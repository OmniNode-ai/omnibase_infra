# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27865: a job's work folder is removed when the job ends.

runner-job-started.sh has always reset the workspace BEFORE a job. Nothing removed it AFTER, so every runner kept its last job's
checkouts (and every sibling checkout) on disk: 5 to 26 GiB of `_work` per runner on h053 and h051, read 2026-12-18. The two general
pools now declare a ``runner-job-completed`` Compose config (its content is the hook, so no new script file exists) and point
ACTIONS_RUNNER_HOOK_JOB_COMPLETED at it. These tests take the hook text out of each pool's compose file, undo Compose's ``$$``
escape and run it against a scratch runner home.

A job that finished is never failed by its own tidy-up, so every case below ends exit 0, including the refusals.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSES = (
    "docker-compose.runners-hp053-ci-runner.yml",
    "docker-compose.runners-hp051-omnibase-ci-runner.yml",
)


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


def _hook_text(compose: str) -> str:
    document = yaml.safe_load(
        (REPO_ROOT / "docker" / compose).read_text(encoding="utf-8")
    )
    return str(document["configs"]["runner-job-completed"]["content"]).replace(
        "$$", "$"
    )


@pytest.fixture(params=COMPOSES)
def hook(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    path = tmp_path_factory.mktemp("hook") / "runner-job-completed.sh"
    path.write_text(_hook_text(request.param), encoding="utf-8")
    return path


def _run_completed(
    hook: Path,
    runner_home: Path,
    *,
    work_dir: str | None = None,
    refuse_sudo_in: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["RUNNER_HOME"] = str(runner_home)
    if refuse_sudo_in is not None:
        # a lab host lets its user sudo, a runner image lets the runner user sudo one rm only: the scoped fallback is not under test
        shim = refuse_sudo_in / "sudo"
        shim.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        shim.chmod(0o755)
        env["PATH"] = f"{refuse_sudo_in}{os.pathsep}{env['PATH']}"
    if work_dir is not None:
        env["RUNNER_WORK_DIR"] = work_dir
    return subprocess.run(
        ["bash", str(hook)],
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
def test_every_checkout_is_removed_and_the_runner_state_is_kept(
    hook: Path, tmp_path: Path
) -> None:
    runner_home = tmp_path / "actions-runner"
    work = _populate(runner_home)

    result = _run_completed(hook, runner_home)

    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in work.iterdir()) == [
        ".pnpm-store",
        "_PipelineMapping",
        "_actions",
        "_temp",
        "_tool",
    ]
    assert (work / "_tool" / "Python" / "3.12.10").is_dir()
    assert "cleaned" in result.stdout


@needs_gnu
def test_an_empty_work_folder_is_a_clean_pass(hook: Path, tmp_path: Path) -> None:
    runner_home = tmp_path / "actions-runner"
    (runner_home / "_work").mkdir(parents=True)

    result = _run_completed(hook, runner_home)

    assert result.returncode == 0, result.stderr
    assert "cleaned" in result.stdout


@needs_gnu
def test_a_work_folder_outside_the_runner_home_is_refused_and_untouched(
    hook: Path, tmp_path: Path
) -> None:
    runner_home = tmp_path / "actions-runner"
    runner_home.mkdir()
    outside = tmp_path / "elsewhere"
    (outside / "keep_me").mkdir(parents=True)

    result = _run_completed(hook, runner_home, work_dir="../elsewhere")

    assert result.returncode == 0, result.stderr
    assert "refusing" in result.stderr
    assert (outside / "keep_me").is_dir()


@needs_gnu
def test_the_runner_home_itself_is_never_the_work_folder(
    hook: Path, tmp_path: Path
) -> None:
    runner_home = tmp_path / "actions-runner"
    (runner_home / "config.sh").parent.mkdir(parents=True)
    (runner_home / "config.sh").write_text("#!/bin/sh\n")

    result = _run_completed(hook, runner_home, work_dir=".")

    assert result.returncode == 0, result.stderr
    assert "refusing" in result.stderr
    assert (runner_home / "config.sh").is_file()


@needs_gnu
@pytest.mark.skipif(os.geteuid() == 0, reason="root can remove a read-only tree")
def test_an_entry_that_cannot_be_removed_is_reported_and_never_fails_the_job(
    hook: Path, tmp_path: Path
) -> None:
    runner_home = tmp_path / "actions-runner"
    work = _populate(runner_home)
    (tmp_path / "bin").mkdir()
    locked = work / "locked_checkout"
    (locked / "inner").mkdir(parents=True)
    (locked / "inner" / "file").write_text("x")
    locked.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        result = _run_completed(hook, runner_home, refuse_sudo_in=tmp_path / "bin")
    finally:
        locked.chmod(stat.S_IRWXU)

    assert result.returncode == 0, result.stderr
    assert "could not remove" in result.stderr
    assert not (work / "sibling_checkout").exists()


@needs_gnu
def test_the_pre_job_reset_also_removes_the_checkouts_an_earlier_job_left(
    tmp_path: Path,
) -> None:
    """The reset before a job used to remove only that job's workspace; the siblings of the last job stayed until a recreate."""
    runner_home = tmp_path / "actions-runner"
    work = _populate(runner_home)
    (work / ".uv-cache" / "wheels").mkdir(parents=True)
    workspace = work / "omnibase_infra" / "omnibase_infra"
    env = dict(os.environ)
    env["RUNNER_HOME"] = str(runner_home)
    env["GITHUB_WORKSPACE"] = str(workspace)
    # The hook refuses a public repository's job (OMN-28212); without its own payload this would read the CI job's.
    event = tmp_path / "event.json"
    event.write_text('{"repository": {"private": true}}', encoding="utf-8")
    env["GITHUB_EVENT_PATH"] = str(event)

    result = subprocess.run(
        ["bash", str(REPO_ROOT / "docker" / "runners" / "runner-job-started.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in work.iterdir()) == [
        ".pnpm-store",
        ".uv-cache",
        "_PipelineMapping",
        "_actions",
        "_temp",
        "_tool",
        "omnibase_infra",
    ]
    assert workspace.is_dir()
    assert not (workspace / "build.log").exists()
