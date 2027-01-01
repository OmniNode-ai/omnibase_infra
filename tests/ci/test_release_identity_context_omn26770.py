# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Exercise the pinned release validator from the hook and CI on an equal-version tree."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
PRE_COMMIT_CONFIG = REPO_ROOT / ".pre-commit-config.yaml"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
CORE_URL = "https://github.com/OmniNode-ai/omnibase_core"
VALIDATOR_MODULE = (
    "omnibase_core.nodes.node_release_identity_check_compute."
    "runtime_release_identity_check"
)
STEP_NAME = "No code merged onto a published version without a bump"


def _hook() -> tuple[str, list[str]]:
    config = yaml.safe_load(PRE_COMMIT_CONFIG.read_text(encoding="utf-8"))
    found = [
        (str(repo["rev"]), [str(arg) for arg in hook.get("args", [])])
        for repo in config["repos"]
        if repo["repo"] == CORE_URL
        for hook in repo.get("hooks") or []
        if hook["id"] == "check-release-identity"
    ]
    assert len(found) == 1
    return found[0]


def _gate_step() -> dict[str, Any]:
    workflow = yaml.safe_load(
        (WORKFLOWS / "fresh-deploy-fitness.yml").read_text(encoding="utf-8")
    )
    (step,) = [
        step
        for step in workflow["jobs"]["release-identity"]["steps"]
        if step.get("name") == STEP_NAME
    ]
    return dict(step)


def _with_context(args: list[str], context: str) -> list[str]:
    patched = list(args)
    patched[patched.index("--context") + 1] = context
    return patched


def _git(root: Path, *argv: str) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *argv,
        ],
        cwd=root,
        env=scrub_git_location_env(os.environ),
        check=True,
        capture_output=True,
        timeout=30,
    )


def _run_validator(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", VALIDATOR_MODULE, *args],
        cwd=root,
        env=scrub_git_location_env(os.environ),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


@pytest.fixture
def equal_version_repo(tmp_path: Path) -> Path:
    """Change packaged source after the v1.0.0 tag, with local CI base refs."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "example"\nversion = "1.0.0"\n', encoding="utf-8"
    )
    example = root / "src" / "example.py"
    example.write_text("VALUE = 1\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "dev")
    _git(root, "add", "pyproject.toml", "src/example.py")
    _git(root, "commit", "-q", "-m", "release 1.0.0")
    _git(root, "tag", "v1.0.0")
    _git(root, "branch", "main")
    _git(root, "switch", "-qc", "feature")
    _git(root, "remote", "add", "origin", ".")
    example.write_text("VALUE = 2\n", encoding="utf-8")
    _git(root, "add", "src/example.py")
    _git(root, "commit", "-q", "-m", "change packaged source at the published version")
    (root / PRE_COMMIT_CONFIG.name).write_bytes(PRE_COMMIT_CONFIG.read_bytes())
    return root


@pytest.fixture
def uv_shim(tmp_path: Path) -> Path:
    """A PATH-first `uv` standing in for `uv run --frozen python` in the gate step."""
    shim = tmp_path / "uv"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'if [ "${1:-}" = "run" ] && [ "${2:-}" = "--frozen" ] && [ "${3:-}" = "python" ]; then\n'
        "  shift 3\n"
        "fi\n"
        f'exec {shlex.quote(sys.executable)} "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    return shim


def _run_gate(
    root: Path,
    uv_shim: Path,
    ref: str,
    base: str,
    head: str,
    *,
    release_pr: bool = False,
) -> subprocess.CompletedProcess[str]:
    env = scrub_git_location_env(os.environ)
    env["PATH"] = f"{uv_shim.parent}{os.pathsep}{env.get('PATH', '')}"
    env.update(
        GITHUB_REF=ref,
        BASE_REF=base,
        HEAD_REF=head,
        RELEASE_PR="true" if release_pr else "false",
    )
    return subprocess.run(
        ["bash", "-c", _gate_step()["run"]],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def test_hook_pins_branch_context() -> None:
    rev, args = _hook()
    assert re.fullmatch(r"dev-\d{14}-[0-9a-f]{12}", rev)
    assert args == ["--root", ".", "--context", "branch"]


def test_ci_gate_matches_the_auto_tag_release_pr_predicate() -> None:
    auto_tag = yaml.safe_load(
        (WORKFLOWS / "auto-tag-on-merge.yml").read_text(encoding="utf-8")
    )
    release_pr = str(_gate_step()["env"]["RELEASE_PR"]).strip()
    predicate = " ".join(release_pr.removeprefix("${{").removesuffix("}}").split())
    job_if = " ".join(str(auto_tag["jobs"]["auto-tag"]["if"]).split())
    assert job_if == f"github.event.pull_request.merged == true && ({predicate})"


def test_hook_args_pass_at_equal_version_in_branch_context(
    equal_version_repo: Path,
) -> None:
    _, args = _hook()
    result = _run_validator(equal_version_repo, *args)
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_same_tree_is_refused_in_release_context(
    equal_version_repo: Path,
) -> None:
    _, args = _hook()
    result = _run_validator(equal_version_repo, *_with_context(args, "release"))
    assert result.returncode == 1, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("ref", "head"),
    [
        pytest.param("refs/pull/9/merge", "feature", id="feature-pr"),
        pytest.param("refs/heads/dev", "", id="dev-push"),
        pytest.param("refs/heads/gh-readonly-queue/dev/pr-9", "", id="dev-merge-queue"),
        pytest.param(
            "refs/pull/9/merge",
            "automation/post-release-dev-bump-1.0.1",
            id="post-release-dev-bump-pr",
        ),
    ],
)
def test_ci_branch_at_equal_version_passes(
    equal_version_repo: Path, uv_shim: Path, ref: str, head: str
) -> None:
    result = _run_gate(equal_version_repo, uv_shim, ref, "dev", head)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "release-identity context: branch" in result.stdout


@pytest.mark.parametrize(
    ("ref", "base", "head", "release_pr"),
    [
        pytest.param("refs/tags/v1.0.0", "dev", "", False, id="tag"),
        pytest.param("refs/heads/main", "main", "", False, id="main-push"),
        pytest.param("refs/pull/9/merge", "main", "dev", False, id="main-pr"),
        pytest.param(
            "refs/pull/9/merge", "dev", "release/1.0.1", False, id="release-ref"
        ),
        pytest.param(
            "refs/pull/9/merge",
            "dev",
            "automation/release-1.0.1-omn-1",
            False,
            id="release-automation-ref",
        ),
        pytest.param(
            "refs/pull/9/merge", "dev", "feature", True, id="auto-tag-release-pr"
        ),
    ],
)
def test_release_ref_at_equal_version_is_refused(
    equal_version_repo: Path,
    uv_shim: Path,
    ref: str,
    base: str,
    head: str,
    release_pr: bool,
) -> None:
    result = _run_gate(
        equal_version_repo, uv_shim, ref, base, head, release_pr=release_pr
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "release-identity context: release" in result.stdout
    assert "NOT ahead of the latest published version 1.0.0" in result.stderr, (
        result.stdout + result.stderr
    )
