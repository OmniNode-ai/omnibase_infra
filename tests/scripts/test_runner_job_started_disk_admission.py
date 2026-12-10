# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Regression coverage for the OMN-16363 pre-job disk-admission gate in
`docker/runners/runner-job-started.sh`.

THE MECHANISM UNDER TEST. Per OMN-16360/OMN-16363: when a self-hosted runner's
free disk drops below a floor, GitHub still dispatches it a job (there is no
runner-side decline/requeue API), and today that job proceeds through
workspace reset, checkout, and dependency-install writes before finally dying
with ENOSPC -- so every rejected attempt still burns real disk. The gate this
file tests makes the hook fail INSTANTLY, before any of those writes, the
moment free space is below the admission floor -- capping each rejected
attempt's I/O cost at a few `df` calls instead of however many megabytes a
partial checkout/cache-write burns before the kernel actually returns ENOSPC.

These are real-subprocess tests (the same style as
test_runner_job_started_root_owned_debris.py): they run the actual hook
script end to end via `bash`, with `DISK_ADMISSION_DF_OVERRIDE_KB` as the test
seam that lets a free-space reading be injected without needing a real
near-full filesystem.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOK_SCRIPT = REPO_ROOT / "docker" / "runners" / "runner-job-started.sh"

FIVE_GB_KB = 5 * 1024 * 1024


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


pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        not _has_gnu_realpath_m(),
        reason="runner-job-started.sh requires GNU `realpath -m` (present on "
        "the Ubuntu 22.04 runner image and Linux CI; absent on BSD/macOS "
        "realpath) -- OMN-16363 shares the skip guard with OMN-15134's tests "
        "since it runs through the same main-body path.",
    ),
]


def _run_hook(
    runner_home: Path,
    workspace: Path,
    *,
    avail_kb: int | None,
    runner_name: str = "omninode-runner-1",
    backoff_n: int = 3,
    pause_dir: Path | None = None,
    extra_path: Path | None = None,
    min_free_gb: int = 5,
    mount_readings: dict[Path, tuple[str, int | str]] | None = None,
    after_reset_kb: int | None = None,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if after_reset_kb is not None:
        env["DISK_ADMISSION_DF_OVERRIDE_AFTER_RESET_KB"] = str(after_reset_kb)
    else:
        env.pop("DISK_ADMISSION_DF_OVERRIDE_AFTER_RESET_KB", None)
    env["RUNNER_HOME"] = str(runner_home)
    env["GITHUB_WORKSPACE"] = str(workspace)
    env["RUNNER_NAME"] = runner_name
    env["RUNNER_DISK_ADMISSION_BACKOFF_N"] = str(backoff_n)
    env["RUNNER_DISK_ADMISSION_MIN_FREE_GB"] = str(min_free_gb)
    if mount_readings is not None:
        env["DISK_ADMISSION_DF_OVERRIDE_KB"] = "\n".join(
            f"{mount}\t{filesystem}\t{available}"
            for mount, (filesystem, available) in mount_readings.items()
        )
    elif avail_kb is not None:
        env["DISK_ADMISSION_DF_OVERRIDE_KB"] = str(avail_kb)
    else:
        env.pop("DISK_ADMISSION_DF_OVERRIDE_KB", None)
    if pause_dir is not None:
        env["RUNNER_DISK_ADMISSION_PAUSE_DIR"] = str(pause_dir)
    else:
        env.pop("RUNNER_DISK_ADMISSION_PAUSE_DIR", None)
    if extra_path is not None:
        env["PATH"] = f"{extra_path}:{env.get('PATH', '')}"
    return subprocess.run(
        ["bash", str(HOOK_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_healthy_disk_proceeds_normally(tmp_path: Path) -> None:
    """Above the admission floor, the gate is a no-op and the hook still
    resets the workspace exactly as before OMN-16363 (regression guard)."""
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "omnibase_infra" / "omnibase_infra"
    workspace.mkdir(parents=True)
    (workspace / "stale.txt").write_text("leftover")

    result = _run_hook(runner_home, workspace, avail_kb=FIVE_GB_KB * 10)

    assert result.returncode == 0, result.stderr
    assert "RUNNER-DISK-ADMISSION" not in result.stdout + result.stderr
    assert workspace.is_dir()
    assert not (workspace / "stale.txt").exists()


@pytest.mark.parametrize("short_path", [".", "_work", "_work/_temp"])
def test_separate_filesystem_below_floor_refuses_job(
    tmp_path: Path, short_path: str
) -> None:
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "repo" / "repo"
    workspace.mkdir(parents=True)
    temp = runner_home / "_work" / "_temp"
    temp.mkdir()
    marker = workspace / "stale.txt"
    marker.write_text("untouched")
    short_mount = runner_home / short_path
    readings = {
        runner_home: ("overlay", FIVE_GB_KB * 10),
        runner_home / "_work": ("scratch", FIVE_GB_KB * 10),
        temp: ("temp", FIVE_GB_KB * 10),
    }
    readings[short_mount] = ("short", 1024 * 1024)

    result = _run_hook(runner_home, workspace, avail_kb=None, mount_readings=readings)

    assert result.returncode == 1, result.stdout + result.stderr
    assert "::error title=RUNNER-DISK-ADMISSION:" in result.stdout
    assert f"free on {short_mount} (below" in result.stdout
    if short_path == ".":
        # Not the runner's own work mount: nothing is reset before refusing.
        assert marker.read_text() == "untouched"
    else:
        # The runner's own work mount was reset, re-measured and still short.
        assert not marker.exists()


@pytest.mark.parametrize("unreadable_path", [".", "_work", "_work/_temp"])
def test_one_unreadable_mount_fails_open_and_names_mount(
    tmp_path: Path, unreadable_path: str
) -> None:
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "repo" / "repo"
    workspace.mkdir(parents=True)
    temp = runner_home / "_work" / "_temp"
    temp.mkdir()
    marker = workspace / "stale.txt"
    marker.write_text("reset me")
    unreadable_mount = runner_home / unreadable_path
    readings = {
        runner_home: ("overlay", FIVE_GB_KB * 10),
        runner_home / "_work": ("scratch", FIVE_GB_KB * 10),
        temp: ("temp", FIVE_GB_KB * 10),
    }
    readings[unreadable_mount] = ("unreadable", "unreadable")

    result = _run_hook(runner_home, workspace, avail_kb=None, mount_readings=readings)

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"could not read free space on {unreadable_mount};" in result.stdout
    assert "gate fails open, job proceeds" in result.stdout
    assert not marker.exists()


def test_unreadable_home_does_not_hide_short_work_filesystem(tmp_path: Path) -> None:
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "repo" / "repo"
    workspace.mkdir(parents=True)
    work = runner_home / "_work"

    result = _run_hook(
        runner_home,
        workspace,
        avail_kb=None,
        mount_readings={
            runner_home: ("overlay", "unreadable"),
            work: ("scratch", 1024 * 1024),
        },
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert f"free on {work} (below" in result.stdout
    assert f"could not read free space on {runner_home};" in result.stdout
    assert "job proceeds" not in result.stdout


def test_shared_filesystem_uses_lowest_reading_and_counts_one_refusal(
    tmp_path: Path,
) -> None:
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "repo" / "repo"
    workspace.mkdir(parents=True)
    temp = runner_home / "_work" / "_temp"
    temp.mkdir()
    result = _run_hook(
        runner_home,
        workspace,
        avail_kb=None,
        mount_readings={
            runner_home: ("overlay", FIVE_GB_KB * 10),
            runner_home / "_work": ("scratch", 1024 * 1024),
            temp: ("scratch", 2 * 1024 * 1024),
        },
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert f"free on {runner_home / '_work'} (below" in result.stdout
    assert result.stdout.count("::error title=RUNNER-DISK-ADMISSION:") == 1
    assert (
        runner_home / ".onex-disk-admission/consecutive_failures"
    ).read_text() == "1\n"


@pytest.mark.parametrize("short_mount", ["_work", "extra"])
def test_explicit_mount_is_additional_to_required_mounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short_mount: str
) -> None:
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "repo" / "repo"
    workspace.mkdir(parents=True)
    extra = runner_home / "extra"
    extra.mkdir()
    monkeypatch.setenv("RUNNER_DISK_ADMISSION_MOUNT", str(extra))
    readings = {
        runner_home: ("overlay", FIVE_GB_KB * 10),
        runner_home / "_work": ("scratch", FIVE_GB_KB * 10),
        extra: ("extra", FIVE_GB_KB * 10),
    }
    readings[runner_home / short_mount] = ("short", 1024 * 1024)

    result = _run_hook(runner_home, workspace, avail_kb=None, mount_readings=readings)

    assert result.returncode == 1, result.stdout + result.stderr
    assert f"free on {runner_home / short_mount} (below" in result.stdout


@pytest.mark.parametrize("unreadable", [False, True])
def test_df_reads_actual_write_paths(tmp_path: Path, unreadable: bool) -> None:
    runner_home = tmp_path / "runner home"
    workspace = runner_home / "_work" / "repo" / "repo"
    workspace.mkdir(parents=True)
    temp = runner_home / "_work" / "_temp"
    temp.mkdir()
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    calls = tmp_path / "df-calls"
    (stub_bin / "df").write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$2" >> "{calls}"\n'
        'printf "Filesystem 1024-blocks Used Available Capacity Mounted on\\n"\n'
        'case "$2" in\n'
        f"  */_work) {'exit 1' if unreadable else 'echo /dev/sda1 20000000 19000000 1048576 95% /scratch'} ;;\n"
        "  *) echo overlay 20000000 1000000 19000000 5% / ;;\n"
        "esac\n"
    )
    (stub_bin / "df").chmod(0o755)

    result = _run_hook(runner_home, workspace, avail_kb=None, extra_path=stub_bin)

    assert result.returncode == (0 if unreadable else 1), result.stdout + result.stderr
    one_pass = [str(runner_home), str(runner_home / "_work"), str(temp)]
    # A short _work mount is measured again after the workspace reset.
    # The host's own TMPDIR is read by an unrelated hook step; keep only the
    # runner's write paths.
    read = [
        line
        for line in calls.read_text().splitlines()
        if line.startswith(str(runner_home))
    ]
    assert read == (one_pass if unreadable else one_pass * 2)
    if unreadable:
        assert f"could not read free space on {runner_home / '_work'};" in result.stdout
    else:
        assert f"free on {runner_home / '_work'} (below" in result.stdout


def test_below_floor_fails_instantly_before_any_write(tmp_path: Path) -> None:
    """Below the admission floor, the hook must exit 1 BEFORE the workspace
    reset runs at all -- proving the zero-extra-write claim: the pre-existing
    stale file from a prior job is left completely untouched, not even
    removed and recreated."""
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "omnibase_infra" / "omnibase_infra"
    workspace.mkdir(parents=True)
    marker = workspace / "stale_from_prior_job.txt"
    marker.write_text("leftover")
    before_mtime = marker.stat().st_mtime_ns

    # Well below the 5 GB default floor.
    result = _run_hook(runner_home, workspace, avail_kb=1 * 1024 * 1024)

    assert result.returncode == 1
    assert "::error title=RUNNER-DISK-ADMISSION:" in result.stdout
    assert "below the 5 GB admission floor" in result.stdout
    # The workspace-reset rm -rf / mkdir never ran: the exact same file, with
    # the exact same mtime, is still there.
    assert marker.exists()
    assert marker.stat().st_mtime_ns == before_mtime
    assert marker.read_text() == "leftover"


def test_unreadable_disk_usage_fails_open(tmp_path: Path) -> None:
    """A `df` that cannot be read must never itself take the fleet down --
    the gate fails OPEN and the job proceeds (existing ENOSPC handling remains
    the backstop)."""
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "omnibase_infra" / "omnibase_infra"
    workspace.mkdir(parents=True)

    env = dict(os.environ)
    env["RUNNER_HOME"] = str(runner_home)
    env["GITHUB_WORKSPACE"] = str(workspace)
    env["RUNNER_NAME"] = "omninode-runner-1"
    # Point the mount at a path that cannot resolve via df, with no override set.
    env["RUNNER_DISK_ADMISSION_MOUNT"] = "/definitely/does/not/exist/omn16363"
    env.pop("DISK_ADMISSION_DF_OVERRIDE_KB", None)

    result = subprocess.run(
        ["bash", str(HOOK_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "gate fails open, job proceeds" in result.stdout
    assert workspace.is_dir()


def test_consecutive_failures_below_backoff_do_not_self_pause(
    tmp_path: Path,
) -> None:
    """Fewer than RUNNER_DISK_ADMISSION_BACKOFF_N consecutive admission
    failures must not trigger the self-pause escalation."""
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "omnibase_infra" / "omnibase_infra"
    workspace.mkdir(parents=True)
    pause_dir = tmp_path / "pause"
    pause_dir.mkdir()

    for _ in range(2):  # backoff_n defaults to 3 in this test
        result = _run_hook(
            runner_home,
            workspace,
            avail_kb=1 * 1024 * 1024,
            pause_dir=pause_dir,
            backoff_n=3,
        )
        assert result.returncode == 1

    assert list(pause_dir.iterdir()) == []


def test_backoff_threshold_writes_pause_marker_and_stops_self(
    tmp_path: Path,
) -> None:
    """Crossing the consecutive-failure backoff threshold must write a durable
    pause marker (for the host-side restore guard to find) and invoke
    `docker stop <own-container>` -- the only way a self-hosted runner can
    actually stop accepting new job assignments (fix direction #2)."""
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "omnibase_infra" / "omnibase_infra"
    workspace.mkdir(parents=True)
    pause_dir = tmp_path / "pause"
    pause_dir.mkdir()

    stub_bin = tmp_path / "stubbin"
    stub_bin.mkdir()
    docker_log = tmp_path / "docker_calls.log"
    (stub_bin / "docker").write_text(
        '#!/usr/bin/env bash\necho "$@" >> "' + str(docker_log) + '"\nexit 0\n'
    )
    (stub_bin / "docker").chmod(0o755)

    last_result: subprocess.CompletedProcess[str] | None = None
    for _ in range(3):  # backoff_n=3
        last_result = _run_hook(
            runner_home,
            workspace,
            avail_kb=1 * 1024 * 1024,
            pause_dir=pause_dir,
            backoff_n=3,
            extra_path=stub_bin,
        )
        assert last_result.returncode == 1

    assert last_result is not None
    assert "PAUSING omninode-runner-1" in last_result.stdout

    marker = pause_dir / "omninode-runner-1"
    assert marker.exists(), "expected a durable pause marker after backoff threshold"
    contents = marker.read_text()
    assert "runner=omninode-runner-1" in contents
    assert "reason=consecutive_disk_admission_failures" in contents

    # The self-stop is intentionally backgrounded (sleep 2 then docker stop) so
    # it runs after the hook itself has exited; wait for it here.
    import time

    deadline = time.time() + 10
    while time.time() < deadline and not docker_log.exists():
        time.sleep(0.2)
    assert docker_log.exists(), "expected a backgrounded `docker stop` invocation"
    assert "stop omninode-runner-1" in docker_log.read_text()


def test_self_pause_fails_open_without_pause_dir_mount(tmp_path: Path) -> None:
    """Before the fleet is recreated with the new compose volume, the
    pause-marker directory does not exist inside the container. Self-pause
    must fail open (skip, log, do nothing) -- the per-job admission gate
    above stays fully effective either way."""
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "omnibase_infra" / "omnibase_infra"
    workspace.mkdir(parents=True)
    missing_pause_dir = tmp_path / "does-not-exist" / "pause"

    last_result: subprocess.CompletedProcess[str] | None = None
    for _ in range(3):
        last_result = _run_hook(
            runner_home,
            workspace,
            avail_kb=1 * 1024 * 1024,
            pause_dir=missing_pause_dir,
            backoff_n=3,
        )
        assert last_result.returncode == 1

    assert last_result is not None
    assert "self-pause skipped" in last_result.stdout
    assert "not mounted" in last_result.stdout
    assert not missing_pause_dir.exists()


@pytest.mark.parametrize("existing_marker", [False, True])
def test_failed_self_stop_is_retried_without_replacing_pause_evidence(
    tmp_path: Path, existing_marker: bool
) -> None:
    """OMN-19070: a durable marker does not prove the listener stopped.

    The first docker stop fails. Another low-disk job must retry the stop,
    preserving the original marker for the host-side restore guard.
    """
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "omnibase_infra" / "omnibase_infra"
    workspace.mkdir(parents=True)
    stale = workspace / "stale.txt"
    stale.write_text("untouched")
    pause_dir = tmp_path / "pause"
    pause_dir.mkdir()
    marker = pause_dir / "omninode-runner-1"
    if existing_marker:
        marker.write_text(
            "runner=omninode-runner-1\navail_gb=1.00\n"
            "paused_at=2026-09-21T18:24:00Z\n"
            "reason=consecutive_disk_admission_failures\n"
        )
    seed_marker = marker.read_text() if existing_marker else None
    seed_mtime = marker.stat().st_mtime_ns if existing_marker else None

    stub_bin = tmp_path / "stubbin"
    stub_bin.mkdir()
    docker_log = tmp_path / "docker_calls.log"
    stopped = tmp_path / "stopped"
    (stub_bin / "docker").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$@" >> "{docker_log}"\n'
        f'if [[ $(wc -l < "{docker_log}") -eq 1 ]]; then exit 1; fi\n'
        f'touch "{stopped}"\n'
    )
    (stub_bin / "docker").chmod(0o755)

    result = _run_hook(
        runner_home,
        workspace,
        avail_kb=1024 * 1024,
        pause_dir=pause_dir,
        backoff_n=1,
        extra_path=stub_bin,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not docker_log.exists():
        time.sleep(0.1)
    assert docker_log.exists(), result.stdout + result.stderr
    assert docker_log.read_text().splitlines() == ["stop omninode-runner-1"]
    assert not stopped.exists(), "positive control: first stop deliberately failed"
    original_marker = marker.read_text()
    original_mtime = marker.stat().st_mtime_ns
    if existing_marker:
        assert original_marker == seed_marker
        assert original_mtime == seed_mtime

    result = _run_hook(
        runner_home,
        workspace,
        avail_kb=1024 * 1024,
        pause_dir=pause_dir,
        backoff_n=1,
        extra_path=stub_bin,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not stopped.exists():
        time.sleep(0.1)
    assert stopped.exists(), result.stdout + result.stderr
    assert docker_log.read_text().splitlines() == [
        "stop omninode-runner-1",
        "stop omninode-runner-1",
    ]
    assert marker.read_text() == original_marker
    assert marker.stat().st_mtime_ns == original_mtime
    assert not list(pause_dir.glob("*.tmp"))
    assert stale.read_text() == "untouched"


def test_recovery_clears_consecutive_failure_streak(tmp_path: Path) -> None:
    """A single healthy tick between two low-disk ticks must reset the
    consecutive-failure counter, so backoff only fires on a genuinely
    sustained low-disk condition, not intermittent noise."""
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "omnibase_infra" / "omnibase_infra"

    def _fresh_workspace() -> Path:
        workspace.mkdir(parents=True, exist_ok=True)
        return workspace

    pause_dir = tmp_path / "pause"
    pause_dir.mkdir()

    # Two low-disk failures (below backoff_n=3)...
    for _ in range(2):
        _fresh_workspace()
        result = _run_hook(
            runner_home,
            workspace,
            avail_kb=1 * 1024 * 1024,
            pause_dir=pause_dir,
            backoff_n=3,
        )
        assert result.returncode == 1

    # ...then one healthy tick clears the streak...
    _fresh_workspace()
    healthy = _run_hook(
        runner_home, workspace, avail_kb=FIVE_GB_KB * 10, pause_dir=pause_dir
    )
    assert healthy.returncode == 0

    # ...so two MORE low-disk failures (still below backoff_n=3) must not pause.
    for _ in range(2):
        _fresh_workspace()
        result = _run_hook(
            runner_home,
            workspace,
            avail_kb=1 * 1024 * 1024,
            pause_dir=pause_dir,
            backoff_n=3,
        )
        assert result.returncode == 1

    assert list(pause_dir.iterdir()) == []


def _work_short_readings(
    runner_home: Path, work_kb: int
) -> dict[Path, tuple[str, int]]:
    """Only the runner's own _work tmpfs reads short; home and /data-like
    filesystems are healthy."""
    return {
        runner_home: ("overlay", FIVE_GB_KB * 10),
        runner_home / "_work": ("work-tmpfs", work_kb),
    }


def test_work_mount_short_resets_workspace_then_admits_when_remeasure_clears(
    tmp_path: Path,
) -> None:
    """4.8 GB on the runner's own _work mount reads short only because of the
    previous job's leftover workspace: the hook resets it and, when the
    re-measure reads 7 GB, admits the job."""
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "repo" / "repo"
    workspace.mkdir(parents=True)
    (workspace / "stale.txt").write_text("leftover")

    result = _run_hook(
        runner_home,
        workspace,
        avail_kb=None,
        mount_readings=_work_short_readings(runner_home, int(4.8 * 1024 * 1024)),
        after_reset_kb=7 * 1024 * 1024,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "RUNNER-DISK-ADMISSION" not in result.stdout + result.stderr
    assert "resetting the workspace" in result.stdout
    assert not (workspace / "stale.txt").exists()


def test_work_mount_short_after_reset_still_refuses(tmp_path: Path) -> None:
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "repo" / "repo"
    workspace.mkdir(parents=True)
    (workspace / "stale.txt").write_text("leftover")

    result = _run_hook(
        runner_home,
        workspace,
        avail_kb=None,
        mount_readings=_work_short_readings(runner_home, int(4.8 * 1024 * 1024)),
        after_reset_kb=int(4.8 * 1024 * 1024),
    )

    assert result.returncode == 1
    assert "RUNNER-DISK-ADMISSION" in result.stdout + result.stderr


def test_shared_data_mount_short_is_never_reset(tmp_path: Path) -> None:
    runner_home = tmp_path / "actions-runner"
    workspace = runner_home / "_work" / "repo" / "repo"
    workspace.mkdir(parents=True)
    marker = workspace / "stale.txt"
    marker.write_text("untouched")

    result = _run_hook(
        runner_home,
        workspace,
        avail_kb=None,
        mount_readings={
            runner_home: ("data", int(4.8 * 1024 * 1024)),
            runner_home / "_work": ("work-tmpfs", FIVE_GB_KB * 10),
        },
        after_reset_kb=7 * 1024 * 1024,
    )

    assert result.returncode == 1
    assert "RUNNER-DISK-ADMISSION" in result.stdout + result.stderr
    assert marker.exists()
