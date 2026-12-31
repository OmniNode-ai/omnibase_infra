# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A pool's job hooks run over two runner homes and one shared terraform plugin cache (OMN-24054).

The job-start hook is the script the pool mounts and the job-completed hook is the text a pool's compose file
carries. Both run in bash over a runner directory layout, with the cache reached through each runner's tool cache
link as a CI job reaches it.
"""

from __future__ import annotations

import asyncio
import fcntl
import io
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_infra.handlers.handler_deploy_runners import HandlerDeployRunners
from omnibase_infra.handlers.handler_runner_image_roll import _archive
from omnibase_infra.models.model_deploy_runners_request import ModelDeployRunnersRequest
from omnibase_infra.models.model_runner_terraform_cache_hook import (
    ModelRunnerTerraformCacheHook,
)

_REPO = Path(__file__).resolve().parents[3]
_STARTED = _REPO / "docker" / "runners" / "runner-job-started.sh"
_COMPOSE = _REPO / "docker" / "docker-compose.runners-hp053-ci-runner.yml"
_PINS = "RUNNER_TERRAFORM_PLUGIN_CACHE_KEEP_LOCKED"
_REPO_SLUG = "example-org/example-infra"
_POOLS = tuple(sorted(_COMPOSE.parent.glob("docker-compose.runners*.yml")))

pytestmark = [pytest.mark.integration]


def _installed_library(compose: Path) -> bytes:
    """Read the pool's hook from the same tar stream the rolling installer sends."""
    payload = _archive(
        _REPO, (f"docker/{compose.name}", "docker/runners/runner-job-started.sh")
    )
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        member = archive.extractfile("docker/runners/terraform-cache.bash")
        assert member is not None
        return member.read()


class _Runner:
    def __init__(
        self, root: Path, name: str, shared: Path, hook: Path, compose: Path = _COMPOSE
    ) -> None:
        home = root / name / "home"
        self.runner_home = home / "actions-runner"
        self.work = self.runner_home / "_work"
        self.cache_link = self.work / "_tool" / "terraform-plugin-cache"
        self.hook = hook
        hooks = root / name / "hooks"
        hooks.mkdir(parents=True)
        self.start_hook = hooks / _STARTED.name
        self.start_hook.write_bytes(_STARTED.read_bytes())
        (hooks / "terraform-cache.bash").write_bytes(_installed_library(compose))
        (self.work / "_tool").mkdir(parents=True)
        (self.runner_home / "_diag").mkdir()
        (home / ".cache").mkdir()
        (home / ".cache" / "terraform-plugins").symlink_to(shared)
        event = root / name / "event.json"
        event.write_text('{"repository": {"private": true}}', encoding="utf-8")
        self.env = {
            "PATH": os.environ["PATH"],
            "HOME": str(home),
            "RUNNER_HOME": str(self.runner_home),
            "RUNNER_NAME": name,
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_WORKSPACE": str(self.work / "repo" / "repo"),
            "DISK_ADMISSION_DF_OVERRIDE_KB": str(50 * 1024 * 1024),
            "OMNI_GIT_MIRROR_DISABLE": "1",
            "OMNI_PYPI_CACHE_DISABLE": "1",
            "RUNNER_DIAG_LOG_MAX_AGE_DAYS": "3",
            "RUNNER_TERRAFORM_PLUGIN_CACHE_MAX_MB": "3",
            "ACTIONS_RUNNER_HOOK_JOB_STARTED": str(self.start_hook),
            _PINS: "1",
            "GITHUB_REPOSITORY": _REPO_SLUG,
            "GITHUB_REF": "refs/heads/dev",
        }

    def start_job(self) -> None:
        self._run(self.start_hook)

    def complete_job(self) -> str:
        return self._run(self.hook)

    def _run(self, script: Path) -> str:
        result = subprocess.run(
            ["bash", "-e", str(script)],
            env=self.env,
            cwd=self.runner_home,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout + result.stderr


def _git_env() -> dict[str, str]:
    return scrub_git_location_env(os.environ)


def _lock(runner: _Runner, pins: dict[str, str], path: str = "aws/root") -> Path:
    """A checked-out terraform root whose lock file pins these provider versions."""
    workspace = Path(runner.env["GITHUB_WORKSPACE"])
    lock = workspace / path / ".terraform.lock.hcl"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(
        "".join(
            f'provider "{name}" {{\n  version     = "{version}"\n  hashes = []\n}}\n'
            for name, version in pins.items()
        )
    )
    if not (workspace / ".git").exists():
        subprocess.run(
            ["git", "init", "-q", str(workspace)],
            check=True,
            timeout=30,
            env=scrub_git_location_env(os.environ),
        )
    subprocess.run(
        ["git", "-C", str(workspace), "add", "-A"],
        check=True,
        timeout=30,
        env=scrub_git_location_env(os.environ),
    )
    return lock


def _job(runner: _Runner, pins: dict[str, str] | None = None) -> str:
    runner.start_job()
    if pins is not None:
        _lock(runner, pins)
    return runner.complete_job()


_AWS = "registry.terraform.io/hashicorp/aws"


def _versions(shared: Path, provider: str = _AWS) -> list[str]:
    return sorted(entry.name for entry in (shared / provider).iterdir())


def _cache(shared: Path, *versions: str, provider: str = _AWS) -> None:
    for version in versions:
        (shared / provider / version / "linux_amd64").mkdir(parents=True)


@pytest.fixture
def pool(tmp_path: Path) -> tuple[_Runner, _Runner, Path]:
    document = yaml.safe_load(_COMPOSE.read_text(encoding="utf-8"))
    content = document.get("configs", {}).get("runner-job-completed", {})
    hook = tmp_path / "runner-job-completed.sh"
    hook.write_text(str(content.get("content", "")).replace("$$", "$"))
    shared = tmp_path / "shared-cache"
    shared.mkdir()
    return (
        _Runner(tmp_path, "runner-1", shared, hook),
        _Runner(tmp_path, "runner-2", shared, hook),
        shared,
    )


def _provider(shared: Path, version: str, age_days: int) -> Path:
    folder = shared / "registry.terraform.io/hashicorp/aws" / version / "linux_amd64"
    folder.mkdir(parents=True)
    (folder / "terraform-provider-aws").write_bytes(os.urandom(2 * 1024 * 1024))
    stamp = time.time() - age_days * 86400
    os.utime(folder, (stamp, stamp))
    return folder


def test_a_job_leaves_no_checkout_or_old_log_and_links_the_shared_cache(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    runner, _, shared = pool
    old_log = runner.runner_home / "_diag" / "Worker_old.log"
    old_log.write_text("x")
    os.utime(old_log, (0, 0))

    runner.start_job()
    checkout = runner.work / "repo" / "repo"
    sibling = runner.work / "sibling"
    checkout.mkdir(parents=True, exist_ok=True)
    (checkout / "build.log").write_text("x")
    sibling.mkdir()
    runner.complete_job()

    assert not checkout.exists()
    assert not sibling.exists()
    assert not old_log.exists()
    assert runner.cache_link.resolve() == shared.resolve()


def test_the_trim_waits_for_a_shared_lock_taken_through_another_runners_link(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    """What a `terraform init` step holding `flock -s` on its own `$TF_PLUGIN_CACHE_DIR/.lock` gets."""
    first, second, shared = pool
    _job(first, {_AWS: "5.1.0"})
    _cache(shared, "5.0.0", "5.1.0")

    with (first.cache_link / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        held_log = _job(second)
        assert _versions(shared) == ["5.0.0", "5.1.0"]
        assert "locked by another runner" in held_log

    _job(second)

    assert _versions(shared) == ["5.1.0"]


@pytest.mark.parametrize("compose", _POOLS, ids=lambda path: path.stem)
def test_every_pool_keeps_only_the_locked_versions(
    tmp_path: Path, compose: Path
) -> None:
    document = yaml.safe_load(compose.read_text(encoding="utf-8"))
    services = document["services"]
    mounts = set()
    for name, service in services.items():
        setting = service["environment"]
        assert setting.get(_PINS) == "1", name
        assert (
            setting["ACTIONS_RUNNER_HOOK_JOB_STARTED"]
            == "/opt/onex-runner-hooks/runner-job-started.sh"
        )
        assert "./runners:/opt/onex-runner-hooks:ro" in service["volumes"]
        (mount,) = [
            volume
            for volume in service["volumes"]
            if isinstance(volume, str) and volume.endswith("/.cache/terraform-plugins")
        ]
        assert "/shared-cache/terraform-plugins:" in mount or mount.startswith(
            "onex-terraform-plugin-cache:"
        )
        mounts.add(mount)
    assert len(mounts) == 1
    hook = tmp_path / "runner-job-completed.sh"
    hook.write_text(
        document["configs"]["runner-job-completed"]["content"].replace("$$", "$")
    )
    shared = tmp_path / "shared-cache"
    shared.mkdir()
    first = next(iter(services.values()))["environment"]
    runner = _Runner(tmp_path, "runner-1", shared, hook, compose)
    runner.env[_PINS] = first[_PINS]
    runner.env["RUNNER_TERRAFORM_PLUGIN_CACHE_MAX_MB"] = first[
        "RUNNER_TERRAFORM_PLUGIN_CACHE_MAX_MB"
    ]
    if "AGENT_TOOLSDIRECTORY" in first:
        tools = tmp_path / "hostedtoolcache"
        runner.env["AGENT_TOOLSDIRECTORY"] = str(tools)
        runner.cache_link = tools / "terraform-plugin-cache"
    runner.start_job()
    assert runner.cache_link.resolve() == shared
    providers = (
        "a.example/vendor/one",
        "a.example/vendor/two",
        "b.example/vendor/one",
    )
    for provider in providers:
        for version in ("6.10.0", "6.9.0", "6.11.0"):
            for arch in ("linux_amd64", "linux_arm64"):
                (runner.cache_link / provider / version / arch).mkdir(parents=True)
    pins = {providers[0]: "6.9.0", providers[1]: "6.11.0"}
    # The first pass after an install records and drops nothing.
    _lock(runner, pins)
    runner.complete_job()
    assert len(_versions(shared, providers[0])) == 3
    _job(runner, pins)
    assert _versions(shared, providers[0]) == ["6.9.0"]
    assert _versions(shared, providers[1]) == ["6.11.0"]
    assert _versions(shared, providers[2]) == []
    assert sorted(p.name for p in (shared / providers[0] / "6.9.0").iterdir()) == [
        "linux_amd64",
        "linux_arm64",
    ]


def test_first_job_redirects_a_private_cache_and_repeated_start_uses_the_same_target(
    pool: tuple[_Runner, _Runner, Path], tmp_path: Path
) -> None:
    runner, other, shared = pool
    tools = tmp_path / "tool cache"
    runner.env.update(
        RUNNER_TOOL_CACHE=str(tools), AGENT_TOOLSDIRECTORY=str(tmp_path / "unused")
    )
    link = tools / "terraform-plugin-cache"
    (link / "old").mkdir(parents=True)
    runner.start_job()
    assert link.resolve() == shared
    (link / "cached").touch()
    runner.start_job()
    other.start_job()
    assert (other.cache_link / "cached").samefile(link / "cached")
    assert not (tmp_path / "unused").exists()


def test_start_replaces_a_stale_link_without_touching_its_target(
    pool: tuple[_Runner, _Runner, Path], tmp_path: Path
) -> None:
    runner, _, shared = pool
    old = tmp_path / "old"
    old.mkdir()
    (old / "file").touch()
    runner.cache_link.symlink_to(old)
    runner.start_job()
    assert runner.cache_link.samefile(shared)
    assert (old / "file").is_file()


def test_start_requires_a_declared_limit_and_a_runner_name(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    runner, other, shared = pool
    del runner.env[_PINS]
    runner.start_job()
    assert not runner.cache_link.exists()
    other.env["RUNNER_NAME"] = "bad/name"
    other.start_job()
    assert not other.cache_link.exists()
    assert not list(shared.iterdir())


def test_an_exclusive_trim_does_not_block_job_start(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    runner, _, shared = pool
    with (shared / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        runner.start_job()
        assert not runner.cache_link.is_symlink()
    runner.start_job()
    assert runner.cache_link.samefile(shared)
    runner.complete_job()
    with (shared / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        runner.start_job()
        assert not runner.cache_link.is_symlink()
    runner.complete_job()
    assert runner.cache_link.samefile(shared)


def test_start_uses_the_configured_work_directory(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    runner, _, shared = pool
    custom = runner.runner_home / "custom"
    (custom / "_temp").mkdir(parents=True)
    runner.env.update(
        RUNNER_WORK_DIR=custom.name, GITHUB_WORKSPACE=str(custom / "repo/repo")
    )
    runner.start_job()
    assert (custom / "_tool/terraform-plugin-cache").resolve() == shared
    assert not runner.cache_link.exists()
    assert (custom / "repo/repo").is_dir()


def test_a_running_job_protects_the_cache(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    first, second, shared = pool
    _job(first, {_AWS: "5.1.0"})
    first.start_job()
    second.start_job()
    _cache(shared, "5.0.0", "5.1.0")
    _lock(first, {_AWS: "5.1.0"})
    first.complete_job()
    assert _versions(shared) == ["5.0.0", "5.1.0"]
    second.complete_job()
    assert _versions(shared) == ["5.1.0"]


def test_nothing_is_dropped_before_any_lock_file_is_recorded(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    runner, _, shared = pool
    _cache(shared, "5.0.0", "5.1.0")
    _job(runner)
    log = _job(runner)
    assert _versions(shared) == ["5.0.0", "5.1.0"]
    assert "no full checkout" in log


def test_a_partial_checkout_alone_drops_nothing(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    runner, _, shared = pool
    _cache(shared, "5.0.0", "5.1.0")
    for _ in range(2):
        runner.start_job()
        _lock(runner, {_AWS: "5.0.0"}, "aws/unchecked").unlink()
        workspace = Path(runner.env["GITHUB_WORKSPACE"])
        lock = workspace / "aws/kept/.terraform.lock.hcl"
        lock.parent.mkdir(parents=True)
        lock.write_text(f'provider "{_AWS}" {{\n  version = "5.1.0"\n}}\n')
        runner.complete_job()
    assert _versions(shared) == ["5.0.0", "5.1.0"]


def test_every_lock_file_and_ref_adds_its_pins(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    runner, _, shared = pool
    _cache(shared, "1.0.0", "2.0.0", "3.0.0", "4.0.0")
    runner.start_job()
    _lock(runner, {_AWS: "1.0.0"}, "aws/one")
    _lock(runner, {_AWS: "2.0.0"}, "aws/two")
    runner.complete_job()
    runner.env["GITHUB_REF"] = "refs/pull/7/merge"
    _job(runner, {_AWS: "3.0.0"})
    assert _versions(shared) == ["1.0.0", "2.0.0", "3.0.0"]


def test_a_full_checkout_replaces_the_pins_of_its_ref(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    runner, _, shared = pool
    _job(runner, {_AWS: "1.0.0"})
    _cache(shared, "1.0.0", "2.0.0")
    _job(runner, {_AWS: "2.0.0"})
    assert _versions(shared) == ["2.0.0"]


def test_a_pinned_set_over_the_cap_is_kept_and_named(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    runner, _, shared = pool
    old = _provider(shared, "5.0.0", age_days=30)
    new = _provider(shared, "5.1.0", age_days=1)
    runner.env["RUNNER_TERRAFORM_PLUGIN_CACHE_MAX_MB"] = "1"
    _job(runner, {_AWS: "5.0.0"})
    log = _job(runner)
    assert old.is_dir()
    assert not new.exists()
    assert "over its 1 MB cap" in log
    assert f"{_AWS} 5.0.0" in log


def test_an_unreadable_record_drops_nothing(
    pool: tuple[_Runner, _Runner, Path],
) -> None:
    runner, _, shared = pool
    _job(runner, {_AWS: "5.1.0"})
    _cache(shared, "5.0.0", "5.1.0")
    (shared / ".pins" / "broken.json").write_text("{")
    _job(runner)
    assert _versions(shared) == ["5.0.0", "5.1.0"]


def test_failed_cache_hook_drops_nothing(
    pool: tuple[_Runner, _Runner, Path], tmp_path: Path
) -> None:
    runner, _, shared = pool
    runner.env["ACTIONS_RUNNER_HOOK_JOB_STARTED"] = str(
        tmp_path / "unavailable" / _STARTED.name
    )
    old = _provider(shared, "5.0.0", age_days=30)
    new = _provider(shared, "5.1.0", age_days=1)
    assert "unavailable" in runner.complete_job()
    assert old.is_dir()
    assert new.is_dir()


def test_trim_leaves_unrecognized_entries_and_symlinks_alone(
    pool: tuple[_Runner, _Runner, Path], tmp_path: Path
) -> None:
    runner, _, shared = pool
    outside = tmp_path / "outside"
    root = shared / "registry.example/vendor"
    root.mkdir(parents=True)
    (root / "alias").symlink_to(outside)
    for location in (outside, root / "actual"):
        for version in ("1.0.0", "2.0.0", "partial"):
            (location / version / "linux_amd64").mkdir(parents=True)
    (root / "actual" / "3.0.0").symlink_to(outside)
    pins = {"registry.example/vendor/actual": "2.0.0"}
    _job(runner, pins)
    _job(runner, pins)
    assert sorted(item.name for item in outside.iterdir()) == [
        "1.0.0",
        "2.0.0",
        "partial",
    ]
    assert _versions(shared, "registry.example/vendor/actual") == [
        "2.0.0",
        "3.0.0",
        "partial",
    ]


def test_missing_mount_or_unusable_tools_do_not_fail_a_job(
    pool: tuple[_Runner, _Runner, Path], tmp_path: Path
) -> None:
    runner, other, shared = pool
    runner.env["RUNNER_TERRAFORM_PLUGIN_CACHE_DIR"] = str(tmp_path / "missing")
    (runner.cache_link / "private").mkdir(parents=True)
    runner.start_job()
    runner.complete_job()
    assert (runner.cache_link / "private").is_dir()
    assert not (tmp_path / "missing").exists()
    bad_tools = tmp_path / "file"
    bad_tools.touch()
    other.env["RUNNER_TOOL_CACHE"] = str(bad_tools)
    other.start_job()
    other.complete_job()
    assert bad_tools.is_file()
    assert shared.is_dir()


@pytest.mark.parametrize("enabled", [False, True])
def test_initial_install_and_roll_ship_the_same_cache_library(
    tmp_path: Path, enabled: bool
) -> None:
    root = tmp_path / "runner install"
    hooks = root / "docker/runners"
    hooks.mkdir(parents=True)
    compose = tmp_path / "pool.yml"
    compose.write_text("services: {}")
    setting = {_PINS: "1"} if enabled else {}

    class Host(HandlerDeployRunners):
        async def _remote(self, host: str, command: str, timeout: int) -> str:
            if "config --format json" in command:
                return json.dumps({"services": {"pool-1": {"environment": setting}}})
            assert str(root) in command
            subprocess.run(["bash", "-c", command], check=True, timeout=timeout)
            return ""

    request = ModelDeployRunnersRequest(
        host="host",
        host_dir=str(root),
        compose_file=str(compose),
        prefix="pool",
        count=1,
    )
    path = hooks / "terraform-cache.bash"
    for _ in range(2):
        outcome = asyncio.run(Host().handle(request))
        assert outcome.success, outcome.error_message
        if enabled:
            assert path.is_file()
            resource = ModelRunnerTerraformCacheHook()
            assert (
                path.read_bytes()
                == _installed_library(_COMPOSE)
                == resource.content.encode()
            )
            assert path.stat().st_mode & 0o777 == 0o644
        else:
            assert not path.exists()

    class RefusingHost(Host):
        async def _remote(self, host: str, command: str, timeout: int) -> str:
            if "config --format json" in command:
                return await super()._remote(host, command, timeout)
            raise OSError("unwritable hooks directory")

    result = asyncio.run(RefusingHost().handle(request))
    assert result.success is not enabled
    if enabled:
        assert "TERRAFORM-CACHE" in (result.error_message or "")


def test_roll_omits_the_library_for_an_unconfigured_pool(tmp_path: Path) -> None:
    name = "docker/docker-compose.runners-sample.yml"
    path = tmp_path / name
    path.parent.mkdir()
    path.write_text("services: {}")
    with tarfile.open(fileobj=io.BytesIO(_archive(tmp_path, (name,)))) as archive:
        assert archive.getnames() == [name]


@pytest.fixture
def recorded_response(request: pytest.FixtureRequest) -> dict[str, list[str]]:
    marker = request.node.get_closest_marker("live_contact")
    assert marker is not None
    recording = json.loads((_REPO / marker.args[0]).read_text(encoding="utf-8"))
    assert (
        recording["_provenance"]["source"] and recording["_provenance"]["captured_utc"]
    )
    return {"versions": list(recording["response"]["versions"])}


@pytest.mark.live_contact(
    "tests/ci/fixtures/ci_live_contact/terraform_provider_versions_omn28167.json"
)
def test_recorded_provider_versions_converge_on_the_locked_one(
    pool: tuple[_Runner, _Runner, Path], recorded_response: dict[str, list[str]]
) -> None:
    first, second, shared = pool
    _job(second, {_AWS: "6.71.0"})
    first.start_job()
    second.start_job()
    versions = recorded_response["versions"]
    assert len(versions) == 6
    for release in versions:
        (first.cache_link / _AWS / release / "linux_amd64").mkdir(parents=True)
    first.complete_job()
    assert sorted(p.name for p in (second.cache_link / _AWS).iterdir()) == versions
    second.complete_job()
    assert _versions(shared) == ["6.71.0"]
