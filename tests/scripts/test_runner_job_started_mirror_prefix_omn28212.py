# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A mirror rewrite for one repository must not capture another one (OMN-28212).

git matches ``url.<base>.insteadOf`` by the START of the address, so the rewrite
the runner hook installs for ``.../omniclaude`` also rewrote every repository
whose name starts with ``omniclaude`` to ``<mirror>/omniclaude.git<rest>``,
which the mirror daemon answers with "access denied or repository not exported".

Every test here runs real git against the settings the real hook functions
write to ``GITHUB_ENV``. The first set covers every repository of the registry,
plus one unknown name for each character a repository name may continue with,
so a repository added later cannot bring the fault back.
"""

from __future__ import annotations

import os
import string
import subprocess
from pathlib import Path

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)
from tests.scripts import test_runner_job_started_mirror_rewrite as rewrite_tests
from tests.scripts.test_runner_job_started_mirror_rewrite import (
    _functions_only_script,
    _github_env_pairs,
    _make_mirror_repo,
    _run_functions,
    _seed_own_repo_workspace,
)

# The real `git daemon` fixture of the rewrite tests.
mirror_daemon = rewrite_tests.mirror_daemon

pytestmark = [pytest.mark.unit]

REPO_ROOT = Path(__file__).resolve().parents[2]
_REGISTRY = yaml.safe_load((REPO_ROOT / "config/lab_proof_profiles.yaml").read_text())
_MIRRORED = (REPO_ROOT / "docker/runners/git-mirror-repos.txt").read_text().split()
ALL_REPOS = sorted(
    {entry.split("/", 1)[1] for entry in _REGISTRY["registry_repos"]}
    | {entry["repo"].split("/", 1)[1] for entry in _REGISTRY["excluded_repos"]}
    | set(_MIRRORED)
)
# Every character GitHub allows in a repository name.
NAME_CHARS = string.ascii_letters + string.digits + "._-"

_ORG = "https://github.com/OmniNode-ai"
_MIRROR = "git://mirror.test:9418"


def _job_git_env(tmp_path: Path, pairs: list[tuple[str, str]]) -> dict[str, str]:
    """What a job step's git sees on top of a scrubbed environment: the
    GIT_CONFIG_* set the hook wrote, and none of this host's own git config."""
    env = {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_COUNT": str(len(pairs)),
        "HOME": str(tmp_path),
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }
    for index, (key, value) in enumerate(pairs):
        env[f"GIT_CONFIG_KEY_{index}"] = key
        env[f"GIT_CONFIG_VALUE_{index}"] = value
    return env


def _git(job_env: dict[str, str], cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env={**scrub_git_location_env(os.environ), **job_env},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, f"git {' '.join(args)}: {result.stderr}"
    return result.stdout.strip()


def _installed_pairs(
    tmp_path: Path, rewrites: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    """Runs the hook's own add-pair and flush for each (mirror, upstream)."""
    github_env = tmp_path / "github_env"
    github_env.write_text("")
    calls = "".join(
        f"_c2_rewrite_add_pair '{mirror}' '{upstream}'\n"
        for mirror, upstream in rewrites
    )
    driver = tmp_path / "driver.sh"
    driver.write_text(_functions_only_script() + "\n" + calls + "_c2_rewrite_flush\n")
    result = subprocess.run(
        ["bash", str(driver)],
        env={**os.environ, "GITHUB_ENV": str(github_env)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    count, pairs = _github_env_pairs(github_env)
    assert count == len(pairs)
    return pairs


def _resolved_urls(
    tmp_path: Path, pairs: list[tuple[str, str]], urls: list[str]
) -> dict[str, tuple[str, str]]:
    """url -> (address git fetches, address git pushes), as real git resolves."""
    repo = tmp_path / "resolve"
    env = _job_git_env(tmp_path, pairs)
    if not repo.exists():
        _git(env, tmp_path, "init", "--quiet", str(repo))
    config = repo / ".git" / "config"
    base = config.read_text().split("[remote ", 1)[0]
    config.write_text(
        base
        + "".join(f'[remote "r{i}"]\n\turl = {url}\n' for i, url in enumerate(urls))
    )
    resolved: dict[str, dict[str, str]] = {}
    for line in _git(env, repo, "remote", "-v").splitlines():
        name, rest = line.split("\t", 1)
        address, kind = rest.rsplit(" ", 1)
        resolved.setdefault(name, {})[kind] = address
    return {
        url: (resolved[f"r{i}"]["(fetch)"], resolved[f"r{i}"]["(push)"])
        for i, url in enumerate(urls)
    }


def _other_addresses(repo: str) -> list[str]:
    """Every address the rewrite of `repo` must leave alone: each other registry
    repository, and an unknown name for each character that can follow."""
    names = [other for other in ALL_REPOS if other != repo]
    names += [f"{repo}{char}new" for char in NAME_CHARS]
    names += [f"{repo}{char}" for char in NAME_CHARS]
    return [f"{_ORG}/{name}{suffix}" for name in names for suffix in ("", ".git")]


def test_the_registry_holds_names_that_start_with_another_name() -> None:
    """The fault needs such a pair; this keeps the list the tests read honest."""
    assert [
        (short, long)
        for short in ALL_REPOS
        for long in ALL_REPOS
        if long != short and long.startswith(short)
    ]


@pytest.mark.parametrize("repo", ALL_REPOS)
def test_checkout_rewrite_reaches_only_its_own_repository(
    tmp_path: Path, repo: str
) -> None:
    """The sibling actions/checkout rewrite: the address with no `.git`."""
    upstream = f"{_ORG}/{repo}"
    mirror = f"{_MIRROR}/{repo}.git"
    pairs = _installed_pairs(tmp_path, [(mirror, upstream)])

    others = _other_addresses(repo) + [f"{upstream}.git"]
    resolved = _resolved_urls(tmp_path, pairs, [upstream, *others])

    assert resolved[upstream] == (mirror, upstream)
    captured = {url: got for url, got in resolved.items() if url != upstream}
    assert {u: g for u, g in captured.items() if g != (u, u)} == {}


@pytest.mark.parametrize("repo", ALL_REPOS)
def test_uv_rewrite_reaches_only_its_own_repository(tmp_path: Path, repo: str) -> None:
    """The uv git-dependency rewrite: the `.git` address."""
    upstream = f"{_ORG}/{repo}.git"
    mirror = f"{_MIRROR}/{repo}.git"
    pairs = _installed_pairs(tmp_path, [(mirror, upstream)])

    others = [u for u in _other_addresses(repo) if u != upstream]
    others += [f"{_ORG}/{repo}"] + [f"{upstream}{char}" for char in NAME_CHARS]
    resolved = _resolved_urls(tmp_path, pairs, [upstream, *others])

    assert resolved[upstream] == (mirror, upstream)
    captured = {url: got for url, got in resolved.items() if url != upstream}
    assert {u: g for u, g in captured.items() if g != (u, u)} == {}


def test_every_repository_rewritten_at_once_reaches_its_own_mirror(
    tmp_path: Path,
) -> None:
    """Both rewrite forms for every repository, plus two names one character
    apart: a guard must never override another repository's own rewrite."""
    names = [*ALL_REPOS, "omnidash2"]
    rewrites = [
        (f"{_MIRROR}/{name}.git", f"{_ORG}/{name}{suffix}")
        for name in names
        for suffix in ("", ".git")
    ]
    pairs = _installed_pairs(tmp_path, rewrites)

    resolved = _resolved_urls(tmp_path, pairs, [upstream for _, upstream in rewrites])

    assert resolved == {upstream: (mirror, upstream) for mirror, upstream in rewrites}


def test_real_fetch_and_push_beside_a_mirrored_sibling(
    tmp_path: Path, mirror_daemon: tuple[str, int, Path]
) -> None:
    """The failure as it happened: a job of one repository whose workflow also
    checks out a sibling whose name is the start of its own. Real git fetches and pushes with the settings
    the hook writes; a directory stands in for github.com."""
    host, port, mirror_root = mirror_daemon
    upstream_root = tmp_path / "upstream"
    org = upstream_root / "OmniNode-ai"
    org.mkdir(parents=True)
    upstream_shas = {
        name: _make_mirror_repo(org, name)
        for name in ("omniclaude", "omniclaude-sibling")
    }
    _make_mirror_repo(mirror_root, "omniclaude", branch="dev")
    _make_mirror_repo(mirror_root, "omniclaude", branch="served-by-mirror")
    workflow = """\
jobs:
  test-job:
    steps:
      - uses: actions/checkout@v4
        with:
          repository: OmniNode-ai/omniclaude
          ref: dev
"""
    workspace, sha = _seed_own_repo_workspace(
        tmp_path, host, port, "omniclaude-sibling", workflow
    )
    server = f"file://{upstream_root}"
    github_env = tmp_path / "github_env"
    github_env.write_text("")
    hook_env = {
        **os.environ,
        "OMNI_GIT_MIRROR_HOST": host,
        "OMNI_GIT_MIRROR_PORT": str(port),
        "GITHUB_ENV": str(github_env),
        "GITHUB_REPOSITORY": "OmniNode-ai/omniclaude-sibling",
        "GITHUB_SERVER_URL": server,
        "GITHUB_SHA": sha,
        "GITHUB_JOB": "test-job",
        "GITHUB_WORKFLOW_REF": (
            "OmniNode-ai/omniclaude-sibling/.github/workflows/test.yml@refs/heads/dev"
        ),
    }
    result = _run_functions(
        workspace_dir=workspace,
        env=hook_env,
        calls='wire_sibling_checkout_mirror_rewrite "$1"\n_c2_rewrite_flush\n',
        tmp_path=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    _, pairs = _github_env_pairs(github_env)
    env = _job_git_env(tmp_path, pairs)

    cases = [
        ("omniclaude-sibling", "", False),
        ("omniclaude-sibling", ".git", False),
        ("omniclaude", "", True),
        ("omniclaude", ".git", False),
    ]
    for index, (name, suffix, from_mirror) in enumerate(cases):
        url = f"{server}/OmniNode-ai/{name}{suffix}"
        heads = _git(env, tmp_path, "ls-remote", "--heads", url)
        assert ("served-by-mirror" in heads) is from_mirror, (url, heads)

        # actions/checkout's sequence: init, remote add, fetch, checkout.
        clone = tmp_path / f"checkout-{index}"
        _git(env, tmp_path, "init", "--quiet", str(clone))
        _git(env, clone, "remote", "add", "origin", url)
        _git(
            env,
            clone,
            "fetch",
            "--quiet",
            "--no-tags",
            "--prune",
            "--no-recurse-submodules",
            "origin",
            "+refs/heads/dev:refs/remotes/origin/dev",
        )
        _git(env, clone, "checkout", "--quiet", "--detach", "origin/dev")

        branch = f"pushed-{index}"
        _git(env, clone, "commit", "--quiet", "--allow-empty", "-m", branch)
        _git(env, clone, "push", "--quiet", "origin", f"HEAD:refs/heads/{branch}")
        pushed = _git(env, clone, "rev-parse", "HEAD")
        assert _git({}, org / f"{name}.git", "rev-parse", branch) == pushed
    assert set(upstream_shas) == {"omniclaude", "omniclaude-sibling"}
