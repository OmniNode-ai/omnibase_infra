# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27865: a job's work folder is removed when the job ends.

runner-job-started.sh has always reset the workspace BEFORE a job. Nothing removed it AFTER, so every runner kept its last job's
checkouts (and every sibling checkout) on disk: 5 to 26 GiB of `_work` per runner on h053 and h051, read 2026-12-18. Every runner
pool declares a ``runner-job-completed`` Compose config (its content is the hook, so no new script file exists) and point
ACTIONS_RUNNER_HOOK_JOB_COMPLETED at it. These tests take the hook text out of each pool's compose file, undo Compose's ``$$``
escape and run it against a scratch runner home.

A job that finished is never failed by its own tidy-up, so every case below ends exit 0, including the refusals.
"""

from __future__ import annotations

import fcntl
import os
import re
import stat
import subprocess
import time
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from omnibase_infra.models.model_runner_tmp_policy import ModelRunnerTmpPolicy

REPO_ROOT = Path(__file__).resolve().parents[2]
# OMN-24054: every runner pool of every runner host. A new pool file is picked up by the glob and fails until it is declared.
COMPOSES = tuple(
    sorted(p.name for p in (REPO_ROOT / "docker").glob("docker-compose.runners*.yml"))
)
# The compose text spells the runner home as a `${...}` default, which `_mount` reads as `VAR`.
TF_TARGET = "VAR/.cache/terraform-plugins"
HOOK_TARGET = "/usr/local/bin/runner-job-completed.sh"
TF_VOLUME = "onex-terraform-plugin-cache"


# The shared directory each pool declares, off its host's system disk (the OMN-27865 `shared-cache/` layout). A host that declares no
# second disk (`TF_VOLUME`) has one named volume, out of every container layer; where Docker keeps it is that host's data root.
def _shared(disk: str, pool: str) -> str:
    return f"{disk}/runners/{pool}/shared-cache/terraform-plugins"


_H051 = "/mnt/h051-nvme"
_H053 = "/mnt/h053-nvme"
_H202 = "/scratch"
# The pool files of the third disk host carry that host's name, so their directory follows from the role the file name ends in.
_H202_ROLES = (
    ("-customer-plane-runner.yml", "customer-plane"),
    ("-verify-runner.yml", "verify"),
    ("-ci-mq-runner.yml", "merge-queue"),
    ("-ci-runner.yml", "general"),
)
_DECLARED = {
    f"docker-compose.runners-{stem}.yml": source
    for stem, source in {
        "hp051-ci-mq-runner": _shared(_H051, "hp051-ci-mq-runner"),
        "hp051-ci-runner": _shared(_H051, "hp051-ci-runner"),
        "hp051-omnibase-ci-runner": _shared(_H051, "hp051-omnibase-ci-runner"),
        "hp051-omnibase-ci-runner-ephemeral": _shared(
            _H051, "hp051-omnibase-ci-runner"
        ),
        "hp053-ci-runner": _shared(_H053, "hp053-ci-runner"),
        "hp053-ci-mq-runner": _shared(_H053, "hp053-ci-mq-runner"),
        "ephemeral-proof": TF_VOLUME,
        "omninode-air-runner": TF_VOLUME,
        "omninode-mini-runner": TF_VOLUME,
        "omninode-studio-runner": TF_VOLUME,
        "omninode-studio-ci-runner": TF_VOLUME,
    }.items()
} | {"docker-compose.runners.yml": TF_VOLUME}


def _expected_source(compose: str) -> str:
    if compose in _DECLARED:
        return _DECLARED[compose]
    return next(
        _shared(_H202, pool) for suffix, pool in _H202_ROLES if compose.endswith(suffix)
    )


def _document(compose: str) -> dict[str, Any]:
    return cast(
        "dict[str, Any]",
        yaml.safe_load((REPO_ROOT / "docker" / compose).read_text(encoding="utf-8")),
    )


def _mount(volume: object) -> tuple[str, str]:
    if isinstance(volume, dict):
        return str(volume.get("source", "")), str(volume["target"])
    text = re.sub(r"\$\{[^}]*\}", "VAR", str(volume))
    source, target = [*text.split(":"), ""][:2]
    return source, target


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
    """The pool's hook, or nothing for a pool that declares none, so that pool's tests fail one by one."""
    configs = _document(compose).get("configs", {})
    content = configs.get("runner-job-completed", {}).get("content", "")
    return str(content).replace("$$", "$")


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
    diag_days: str | None = None,
    shared: Path | None = None,
    cap_mb: str | None = None,
    keep: str | None = None,
    in_use_minutes: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.pop("RUNNER_DIAG_LOG_MAX_AGE_DAYS", None)
    env.pop("RUNNER_WORK_DIR", None)
    env.pop("RUNNER_TERRAFORM_PLUGIN_CACHE_MAX_MB", None)
    if cap_mb is not None:
        env["RUNNER_TERRAFORM_PLUGIN_CACHE_MAX_MB"] = cap_mb
    for name, value in (
        ("RUNNER_TERRAFORM_PLUGIN_CACHE_KEEP_VERSIONS", keep),
        ("RUNNER_TERRAFORM_PLUGIN_CACHE_IN_USE_MINUTES", in_use_minutes),
    ):
        env.pop(name, None)
        if value is not None:
            env[name] = value
    # A CI runner sets these; the hook must only ever act on the scratch runner home here.
    env.pop("RUNNER_TOOL_CACHE", None)
    env.pop("AGENT_TOOLSDIRECTORY", None)
    env["RUNNER_TERRAFORM_PLUGIN_CACHE_DIR"] = str(
        shared if shared is not None else runner_home / "no-shared-cache"
    )
    if diag_days is not None:
        env["RUNNER_DIAG_LOG_MAX_AGE_DAYS"] = diag_days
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


@pytest.mark.parametrize("compose", COMPOSES)
def test_every_runner_runs_the_hook_with_a_declared_log_age_limit(compose: str) -> None:
    for name, service in _document(compose)["services"].items():
        env = service["environment"]
        assert env["ACTIONS_RUNNER_HOOK_JOB_COMPLETED"] == HOOK_TARGET, name
        assert int(env["RUNNER_DIAG_LOG_MAX_AGE_DAYS"]) > 0, name
        assert {"source": "runner-job-completed", "target": HOOK_TARGET} in service[
            "configs"
        ], name


@pytest.mark.parametrize("compose", COMPOSES)
def test_every_runner_mounts_the_one_shared_terraform_plugin_cache(
    compose: str,
) -> None:
    document = _document(compose)
    for name, service in document["services"].items():
        sources = [s for s, t in map(_mount, service["volumes"]) if t == TF_TARGET]
        assert sources == [_expected_source(compose)], name
    if _expected_source(compose) == TF_VOLUME:
        assert document["volumes"][TF_VOLUME]["name"] == TF_VOLUME


def test_the_terraform_cache_is_a_cache_mount_to_the_installer() -> None:
    """A cache mount is created runner-owned, chowned by the entrypoint and held to the host's declared volume writers."""
    assert ModelRunnerTmpPolicy().is_cache_target(
        TF_TARGET.replace("VAR", "/home/runner")
    )


@needs_gnu
def test_runner_log_files_older_than_the_limit_are_removed(
    hook: Path, tmp_path: Path
) -> None:
    runner_home = tmp_path / "actions-runner"
    diag = runner_home / "_diag"
    (diag / "blocks").mkdir(parents=True)
    old = time.time() - 5 * 86400
    for name in ("Worker_old.log", "blocks/old.log"):
        (diag / name).write_text("x")
        os.utime(diag / name, (old, old))
    (diag / "Runner_live.log").write_text("x")

    result = _run_completed(hook, runner_home, diag_days="3")

    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in diag.rglob("*.log")) == ["Runner_live.log"]


@needs_gnu
def test_no_declared_limit_removes_no_log(hook: Path, tmp_path: Path) -> None:
    runner_home = tmp_path / "actions-runner"
    (runner_home / "_diag").mkdir(parents=True)
    (runner_home / "_diag" / "Worker.log").write_text("x")
    os.utime(runner_home / "_diag" / "Worker.log", (0, 0))

    result = _run_completed(hook, runner_home)

    assert result.returncode == 0, result.stderr
    assert (runner_home / "_diag" / "Worker.log").is_file()


# The pools whose uv cache is inside the work folder and whose hook does not check it (OMN-28167 has its own test).
UV_IN_WORK_COMPOSES = tuple(
    name
    for name in COMPOSES
    if any(
        "/_work/" in str(service["environment"].get("UV_CACHE_DIR", ""))
        for service in _document(name)["services"].values()
    )
    and "RUNNER_UV_CACHE_DROP_PERCENT" not in _hook_text(name)
)


@needs_gnu
@pytest.mark.parametrize("compose", UV_IN_WORK_COMPOSES)
def test_a_uv_cache_that_lives_in_the_work_folder_is_kept(
    compose: str, tmp_path: Path
) -> None:
    hook_path = tmp_path / "runner-job-completed.sh"
    hook_path.write_text(_hook_text(compose), encoding="utf-8")
    runner_home = tmp_path / "actions-runner"
    work = _populate(runner_home)
    (work / ".uv-cache" / "wheels").mkdir(parents=True)

    result = _run_completed(hook_path, runner_home)

    assert result.returncode == 0, result.stderr
    assert (work / ".uv-cache" / "wheels").is_dir()
    assert not (work / "sibling_checkout").exists()


@needs_gnu
def test_the_hook_points_the_tool_cache_at_the_shared_terraform_cache(
    hook: Path, tmp_path: Path
) -> None:
    """CI's `<tool cache>/terraform-plugin-cache` becomes a link to the shared mount; a per-runner copy left there goes."""
    runner_home = tmp_path / "actions-runner"
    work = _populate(runner_home)
    shared = tmp_path / "shared-terraform"
    (shared / "registry.terraform.io").mkdir(parents=True)
    (work / "_tool" / "terraform-plugin-cache" / "old").mkdir(parents=True)

    for _ in range(2):
        result = _run_completed(hook, runner_home, shared=shared)
        assert result.returncode == 0, result.stderr

    link = work / "_tool" / "terraform-plugin-cache"
    assert link.is_symlink()
    assert link.resolve() == shared.resolve()
    assert sorted(p.name for p in shared.iterdir()) == ["registry.terraform.io"]


@needs_gnu
def test_no_shared_mount_leaves_the_tool_cache_copy_alone(
    hook: Path, tmp_path: Path
) -> None:
    runner_home = tmp_path / "actions-runner"
    work = _populate(runner_home)
    local = work / "_tool" / "terraform-plugin-cache"
    (local / "old").mkdir(parents=True)

    result = _run_completed(hook, runner_home)

    assert result.returncode == 0, result.stderr
    assert not local.is_symlink()
    assert (local / "old").is_dir()


def _provider(shared: Path, version: str, age_days: int, mib: int) -> Path:
    """One provider version in terraform's `host/namespace/type/version/os_arch` cache layout."""
    folder = shared / "registry.terraform.io/hashicorp/aws" / version / "linux_amd64"
    folder.mkdir(parents=True)
    (folder / "terraform-provider-aws").write_bytes(os.urandom(mib * 1024 * 1024))
    stamp = time.time() - age_days * 86400
    os.utime(folder, (stamp, stamp))
    return folder


@pytest.mark.parametrize("compose", COMPOSES)
def test_every_runner_declares_a_size_cap_for_the_shared_terraform_cache(
    compose: str,
) -> None:
    for name, service in _document(compose)["services"].items():
        cap = service["environment"]["RUNNER_TERRAFORM_PLUGIN_CACHE_MAX_MB"]
        assert int(cap) > 0, name


@needs_gnu
def test_a_shared_cache_over_its_cap_does_not_read_as_empty_through_the_link(
    hook: Path, tmp_path: Path
) -> None:
    """CI's own cap runs `du -sm` on the tool cache link, which reads 0, so the pool's hook must measure the target."""
    runner_home = tmp_path / "actions-runner"
    _populate(runner_home)
    shared = tmp_path / "shared-terraform"
    old = _provider(shared, "5.0.0", age_days=30, mib=2)
    new = _provider(shared, "5.1.0", age_days=1, mib=2)

    result = _run_completed(hook, runner_home, shared=shared, cap_mb="3")

    assert result.returncode == 0, result.stderr
    assert not old.exists()
    assert new.is_dir()


@needs_gnu
def test_a_shared_cache_that_eviction_cannot_bring_under_its_cap_is_emptied(
    hook: Path, tmp_path: Path
) -> None:
    runner_home = tmp_path / "actions-runner"
    _populate(runner_home)
    shared = tmp_path / "shared-terraform"
    shared.mkdir()
    (shared / "stray").write_bytes(os.urandom(2 * 1024 * 1024))

    result = _run_completed(hook, runner_home, shared=shared, cap_mb="1")

    assert result.returncode == 0, result.stderr
    assert shared.is_dir()
    assert [p.name for p in shared.iterdir()] == [".lock"]


@needs_gnu
def test_a_shared_cache_under_its_cap_is_kept(hook: Path, tmp_path: Path) -> None:
    runner_home = tmp_path / "actions-runner"
    _populate(runner_home)
    shared = tmp_path / "shared-terraform"
    kept = _provider(shared, "5.0.0", age_days=30, mib=2)

    result = _run_completed(hook, runner_home, shared=shared, cap_mb="8192")

    assert result.returncode == 0, result.stderr
    assert kept.is_dir()


# OMN-28172: the shared cache keeps a declared number of versions of each provider. A version installed inside the
# declared window stays whatever its number, because a job that started before this one may still be reading it.
_LONGEST_JOB_MINUTES = 55


def _version(shared: Path, provider: str, version: str, age_minutes: int) -> Path:
    folder = shared / "registry.terraform.io/hashicorp" / provider / version
    (folder / "linux_amd64").mkdir(parents=True)
    (folder / "linux_amd64" / f"terraform-provider-{provider}").write_text("x")
    stamp = time.time() - age_minutes * 60
    os.utime(folder / "linux_amd64", (stamp, stamp))
    os.utime(folder, (stamp, stamp))
    return folder


def _versions(shared: Path, provider: str) -> list[str]:
    folder = shared / "registry.terraform.io/hashicorp" / provider
    return sorted(p.name for p in folder.iterdir())


def _run_keep(
    compose: str,
    tmp_path: Path,
    *,
    keep: str | None = "2",
    in_use_minutes: str | None = "120",
) -> subprocess.CompletedProcess[str]:
    hook_path = tmp_path / "runner-job-completed.sh"
    hook_path.write_text(_hook_text(compose), encoding="utf-8")
    runner_home = tmp_path / "actions-runner"
    runner_home.mkdir(exist_ok=True)
    return _run_completed(
        hook_path,
        runner_home,
        shared=tmp_path / "shared-terraform",
        cap_mb="8192",
        keep=keep,
        in_use_minutes=in_use_minutes,
    )


@pytest.mark.parametrize("compose", COMPOSES)
def test_every_runner_declares_two_cached_versions_and_a_window_longer_than_a_job(
    compose: str,
) -> None:
    for name, service in _document(compose)["services"].items():
        env = service["environment"]
        assert env["RUNNER_TERRAFORM_PLUGIN_CACHE_KEEP_VERSIONS"] == "2", name
        window = int(env["RUNNER_TERRAFORM_PLUGIN_CACHE_IN_USE_MINUTES"])
        assert window >= 2 * _LONGEST_JOB_MINUTES, name


@needs_gnu
@pytest.mark.parametrize("compose", COMPOSES)
def test_the_two_highest_versions_of_each_provider_stay(
    compose: str, tmp_path: Path
) -> None:
    shared = tmp_path / "shared-terraform"
    # 6.9.0 is the lowest by version number and the newest on disk among the old ones: the number decides.
    for version, age in (("6.9.0", 200), ("6.44.0", 300), ("6.71.0", 900)):
        _version(shared, "aws", version, age)
    for version in ("3.3.0", "3.2.0"):
        _version(shared, "helm", version, 900)

    for _ in range(2):
        result = _run_keep(compose, tmp_path)
        assert result.returncode == 0, result.stderr

    assert _versions(shared, "aws") == ["6.44.0", "6.71.0"]
    assert _versions(shared, "helm") == ["3.2.0", "3.3.0"]


@needs_gnu
def test_an_excess_version_installed_inside_the_window_stays(tmp_path: Path) -> None:
    shared = tmp_path / "shared-terraform"
    _version(shared, "aws", "6.44.0", 119)
    _version(shared, "aws", "6.64.0", 121)
    _version(shared, "aws", "6.69.0", 900)
    _version(shared, "aws", "6.71.0", 900)

    result = _run_keep("docker-compose.runners-hp053-ci-runner.yml", tmp_path)

    assert result.returncode == 0, result.stderr
    assert _versions(shared, "aws") == ["6.44.0", "6.69.0", "6.71.0"]


@needs_gnu
def test_a_platform_folder_written_inside_the_window_keeps_its_version(
    tmp_path: Path,
) -> None:
    """An install still unpacking touches the platform folder, not the version folder."""
    shared = tmp_path / "shared-terraform"
    old = _version(shared, "aws", "6.44.0", 900)
    _version(shared, "aws", "6.69.0", 900)
    _version(shared, "aws", "6.71.0", 900)
    os.utime(old / "linux_amd64")

    result = _run_keep("docker-compose.runners-hp053-ci-runner.yml", tmp_path)

    assert result.returncode == 0, result.stderr
    assert old.is_dir()


@needs_gnu
@pytest.mark.parametrize(
    ("keep", "window"),
    [
        (None, "120"),
        ("", "120"),
        ("0", "120"),
        ("two", "120"),
        ("2", None),
        ("2", ""),
        ("2", "soon"),
    ],
)
def test_an_undeclared_or_unreadable_limit_removes_no_version(
    keep: str | None, window: str | None, tmp_path: Path
) -> None:
    shared = tmp_path / "shared-terraform"
    for version in ("6.44.0", "6.69.0", "6.71.0"):
        _version(shared, "aws", version, 900)

    result = _run_keep(
        "docker-compose.runners-hp053-ci-runner.yml",
        tmp_path,
        keep=keep,
        in_use_minutes=window,
    )

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert len(_versions(shared, "aws")) == 3


@needs_gnu
def test_a_runner_with_no_shared_cache_says_nothing_about_versions(
    tmp_path: Path,
) -> None:
    hook_path = tmp_path / "runner-job-completed.sh"
    hook_path.write_text(
        _hook_text("docker-compose.runners-hp053-ci-runner.yml"), encoding="utf-8"
    )
    runner_home = tmp_path / "actions-runner"
    runner_home.mkdir()

    result = _run_completed(hook_path, runner_home, keep="2", in_use_minutes="120")

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


@needs_gnu
def test_no_version_is_removed_while_a_job_holds_the_cache_lock(
    tmp_path: Path,
) -> None:
    shared = tmp_path / "shared-terraform"
    for version in ("6.44.0", "6.69.0", "6.71.0"):
        _version(shared, "aws", version, 900)

    with (shared / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        result = _run_keep("docker-compose.runners-hp053-ci-runner.yml", tmp_path)

    assert result.returncode == 0, result.stderr
    assert len(_versions(shared, "aws")) == 3
    assert "locked by another runner" in result.stdout


@needs_gnu
def test_an_empty_cache_and_a_stray_file_are_left_alone(tmp_path: Path) -> None:
    shared = tmp_path / "shared-terraform"
    shared.mkdir()
    result = _run_keep("docker-compose.runners-hp053-ci-runner.yml", tmp_path)
    assert result.returncode == 0, result.stderr

    for version in ("6.69.0", "6.71.0"):
        _version(shared, "aws", version, 900)
    stray = shared / "registry.terraform.io/hashicorp/aws/zz-note"
    stray.write_text("x")

    result = _run_keep("docker-compose.runners-hp053-ci-runner.yml", tmp_path)

    assert result.returncode == 0, result.stderr
    assert _versions(shared, "aws") == ["6.69.0", "6.71.0", "zz-note"]


@needs_gnu
def test_a_version_that_cannot_be_removed_does_not_fail_the_job(
    tmp_path: Path,
) -> None:
    shared = tmp_path / "shared-terraform"
    for version in ("6.44.0", "6.69.0", "6.71.0"):
        _version(shared, "aws", version, 900)
    parent = shared / "registry.terraform.io/hashicorp/aws"
    (shared / ".lock").touch()
    parent.chmod(0o555)
    try:
        result = _run_keep("docker-compose.runners-hp053-ci-runner.yml", tmp_path)
    finally:
        parent.chmod(0o755)

    assert result.returncode == 0, result.stderr
    assert "could not remove" in result.stderr


@pytest.mark.parametrize("compose", COMPOSES)
def test_every_dollar_in_the_hook_is_escaped_for_compose(compose: str) -> None:
    """Compose reads a lone `$` as its own interpolation; the tests above undo `$$`, so they cannot see one."""
    raw = str(_document(compose)["configs"]["runner-job-completed"]["content"])
    assert "$" not in raw.replace("$$", ""), compose
