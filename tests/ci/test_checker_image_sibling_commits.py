# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The candidate image holds what its pin names, or the build refuses (OMN-17057).

Run 52064783742 baked provenance naming the pinned omnimarket commit while every
installed omnimarket file came from dev. These tests rebuild that shape with a
real git clone and a fake docker that runs the real in-image probe over a
directory standing for the image.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CHECKER = "src/omnibase_infra/validation/checker_image_sibling_commits.py"
_WORKFLOW = (
    _REPO_ROOT / ".github" / "workflows" / "build-workspace-candidate-runtime.yml"
)
_COMPOSE = "Compose the omnimarket layer onto the candidate (OMN-21279)"
_REFUSE = "Refuse an image that does not hold the pinned commit (OMN-17057)"

pytestmark = pytest.mark.unit


def _git(repo: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    return subprocess.run(
        ["git", "-C", str(repo), *identity, *args],
        check=True,
        capture_output=True,
        text=True,
        env={
            **scrub_git_location_env(os.environ),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
        },
    ).stdout.strip()


def _clone(root: Path, package: str) -> tuple[str, str]:
    """A clone whose HEAD (dev) is one commit past the pinned one."""
    repo = root / package
    source = repo / "src" / package
    source.mkdir(parents=True)
    _git(repo, "init", "-q")
    (source / "__init__.py").write_text("")
    (source / "handler.py").write_text("VALUE = 'pinned'\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "pinned")
    pinned = _git(repo, "rev-parse", "HEAD")
    (source / "handler.py").write_text("VALUE = 'dev'\n")
    _git(repo, "commit", "-qam", "dev")
    return pinned, _git(repo, "rev-parse", "HEAD")


class _Image:
    """A directory standing for the built image, and the docker that reads it."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "image"
        self.site = self.root / "site"
        self.provenance = self.root / "build-provenance.json"
        self.site.mkdir(parents=True)
        self.docker = tmp_path / "docker"
        self.docker.write_text(
            f"#!{sys.executable}\n"
            "import os, sys\n"
            "code = sys.argv[sys.argv.index('-c') + 1]\n"
            "args = sys.argv[sys.argv.index('-c') + 2:]\n"
            f"args[0] = {str(self.provenance)!r}\n"
            f"os.environ['PYTHONPATH'] = {str(self.site)!r}\n"
            "os.execv(sys.executable, [sys.executable, '-S', '-c', code, *args])\n"
        )
        self.docker.chmod(0o755)

    def install(self, clones: Path, package: str, commit: str) -> None:
        repo = clones / package
        head = _git(repo, "rev-parse", "HEAD")
        _git(repo, "checkout", "-q", commit)
        shutil.copytree(repo / "src" / package, self.site / package)
        _git(repo, "checkout", "-q", head)

    def record(self, **refs: str) -> None:
        siblings = {repo: {"vcs_ref": ref} for repo, ref in refs.items()}
        self.provenance.write_text(
            json.dumps({"per_repo_vcs_provenance": {"siblings": siblings}})
        )


def _checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("checker", _REPO_ROOT / _CHECKER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(
    tmp_path: Path, image: _Image, staged: dict[str, str], *pin: str
) -> subprocess.CompletedProcess[str]:
    provenance = tmp_path / "sibling-vcs-provenance.json"
    provenance.write_text(
        json.dumps({"siblings": {r: {"vcs_ref": s} for r, s in staged.items()}})
    )
    repo, revision = (*pin, "", "")[:2]
    out, err = io.StringIO(), io.StringIO()
    path = f"{image.docker.parent}{os.pathsep}{os.environ['PATH']}"
    with (
        patch.dict(os.environ, {"PATH": path}),
        redirect_stdout(out),
        redirect_stderr(err),
    ):
        code = _checker().check_image(
            "candidate:tag",
            str(provenance),
            str(tmp_path / "clones"),
            repo,
            revision,
        )
    return subprocess.CompletedProcess([], code, out.getvalue(), err.getvalue())


def _pin(repo: str, revision: str) -> tuple[str, ...]:
    return (repo, revision)


@pytest.fixture
def market(tmp_path: Path) -> tuple[_Image, str, str]:
    pinned, dev = _clone(tmp_path / "clones", "omnimarket")
    return _Image(tmp_path), pinned, dev


def test_image_built_from_the_pinned_commit_passes(
    tmp_path: Path, market: tuple[_Image, str, str]
) -> None:
    image, pinned, _dev = market
    image.install(tmp_path / "clones", "omnimarket", pinned)
    image.record(omnimarket=pinned)
    result = _run(tmp_path, image, {"omnimarket": pinned}, *_pin("omnimarket", pinned))
    assert result.returncode == 0, result.stderr
    assert f"omnimarket at {pinned}" in result.stdout


def test_dev_files_under_a_pinned_record_are_refused_by_name(
    tmp_path: Path, market: tuple[_Image, str, str]
) -> None:
    image, pinned, dev = market
    image.install(tmp_path / "clones", "omnimarket", dev)
    image.record(omnimarket=pinned)
    result = _run(tmp_path, image, {"omnimarket": pinned}, *_pin("omnimarket", pinned))
    assert result.returncode == 1
    assert f"omnimarket: expected {pinned}" in result.stderr
    assert f"the image holds {dev}" in result.stderr
    assert "omnimarket/handler.py" in result.stderr


def test_the_pin_outranks_a_staged_record_of_another_commit(
    tmp_path: Path, market: tuple[_Image, str, str]
) -> None:
    image, pinned, dev = market
    image.install(tmp_path / "clones", "omnimarket", dev)
    image.record(omnimarket=dev)
    result = _run(tmp_path, image, {"omnimarket": dev}, *_pin("omnimarket", pinned))
    assert result.returncode == 1
    assert f"records '{dev}'" in result.stderr


def test_an_unpinned_layer_must_hold_the_staged_commit(
    tmp_path: Path, market: tuple[_Image, str, str]
) -> None:
    image, staged, dev = market
    image.install(tmp_path / "clones", "omnimarket", dev)
    image.record(omnimarket=staged)
    result = _run(tmp_path, image, {"omnimarket": staged})
    assert result.returncode == 1
    assert f"the image holds {dev}" in result.stderr


def test_right_files_under_a_wrong_record_are_refused(
    tmp_path: Path, market: tuple[_Image, str, str]
) -> None:
    image, pinned, dev = market
    image.install(tmp_path / "clones", "omnimarket", pinned)
    image.record(omnimarket=dev)
    result = _run(tmp_path, image, {"omnimarket": pinned}, *_pin("omnimarket", pinned))
    assert result.returncode == 1
    assert "build provenance" in result.stderr


@pytest.mark.parametrize(
    ("name", "refused"),
    [("later.py", True), ("_version.py", False), ("bundle_pin.toml", False)],
)
def test_files_the_commit_does_not_carry(
    tmp_path: Path, market: tuple[_Image, str, str], name: str, refused: bool
) -> None:
    image, pinned, _dev = market
    image.install(tmp_path / "clones", "omnimarket", pinned)
    (image.site / "omnimarket" / name).write_text("X = 1\n")
    image.record(omnimarket=pinned)
    result = _run(tmp_path, image, {"omnimarket": pinned})
    assert result.returncode == int(refused), result.stderr


def test_a_missing_committed_file_is_refused(
    tmp_path: Path, market: tuple[_Image, str, str]
) -> None:
    image, pinned, _dev = market
    image.install(tmp_path / "clones", "omnimarket", pinned)
    (image.site / "omnimarket" / "handler.py").unlink()
    image.record(omnimarket=pinned)
    result = _run(tmp_path, image, {"omnimarket": pinned})
    assert result.returncode == 1
    assert "omnimarket/handler.py" in result.stderr


def test_a_pinned_sibling_other_than_omnimarket_is_read_too(
    tmp_path: Path, market: tuple[_Image, str, str]
) -> None:
    image, market_pin, _ = market
    core_pin, core_dev = _clone(tmp_path / "clones", "omnibase_core")
    image.install(tmp_path / "clones", "omnimarket", market_pin)
    image.install(tmp_path / "clones", "omnibase_core", core_dev)
    image.record(omnimarket=market_pin, omnibase_core=core_pin)
    staged = {"omnimarket": market_pin, "omnibase_core": core_pin}
    result = _run(tmp_path, image, staged, *_pin("omnibase_core", core_pin))
    assert result.returncode == 1
    assert f"omnibase_core: expected {core_pin}" in result.stderr
    assert "omnimarket: expected" not in result.stderr


@pytest.mark.parametrize(
    "fault", ["no_package", "no_probe", "unknown_commit", "no_source"]
)
def test_anything_unreadable_is_a_refusal(
    tmp_path: Path, market: tuple[_Image, str, str], fault: str
) -> None:
    image, pinned, _dev = market
    image.record(omnimarket=pinned)
    staged = pinned
    if fault != "no_package":
        image.install(tmp_path / "clones", "omnimarket", pinned)
    if fault == "no_probe":
        image.docker.write_text("#!/bin/sh\nexit 125\n")
    if fault == "unknown_commit":
        staged = "0" * 40
    if fault == "no_source":
        repo = tmp_path / "clones" / "omnimarket"
        empty = _git(repo, "hash-object", "-t", "tree", "-w", os.devnull)
        staged = _git(repo, "commit-tree", empty, "-m", "no source")
        image.record(omnimarket=staged)
    result = _run(tmp_path, image, {"omnimarket": staged})
    assert result.returncode == 1
    assert "REFUSED candidate:tag" in result.stderr


def test_half_a_pin_is_a_refusal(
    tmp_path: Path, market: tuple[_Image, str, str]
) -> None:
    image, pinned, _dev = market
    result = _run(tmp_path, image, {"omnimarket": pinned}, "omnimarket")
    assert result.returncode == 1
    assert "set together" in result.stderr


@pytest.mark.parametrize(
    ("built_from", "staged_as", "code"),
    [("pinned", "pinned", 0), ("dev", "pinned", 1), ("dev", "dev", 1)],
)
def test_the_workflow_step_runs_the_check(
    tmp_path: Path,
    market: tuple[_Image, str, str],
    built_from: str,
    staged_as: str,
    code: int,
) -> None:
    """Run the step's own script, so its invocation of the checker is proven."""
    image, pinned, dev = market
    commits = {"pinned": pinned, "dev": dev}
    image.install(tmp_path / "clones", "omnimarket", commits[built_from])
    image.record(omnimarket=commits[staged_as])
    checkout = tmp_path / "checkout"
    (checkout / "workspace").mkdir(parents=True)
    (checkout / "src").symlink_to(_REPO_ROOT / "src")
    (checkout / "workspace" / "sibling-vcs-provenance.json").write_text(
        json.dumps({"siblings": {"omnimarket": {"vcs_ref": commits[staged_as]}}})
    )
    _, step = _named(_REFUSE)
    env = dict(
        os.environ,
        PATH=f"{image.docker.parent}{os.pathsep}{os.environ['PATH']}",
        CANDIDATE_IMAGE="candidate:tag",
        CLONES_ROOT=str(tmp_path / "clones"),
        PINNED_REPO="omnimarket",
        PINNED_REVISION=pinned,
    )
    result = subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == code, result.stderr


def _steps() -> list[dict]:
    workflow = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))
    return workflow["jobs"]["build-workspace-candidate"]["steps"]


def _named(name: str) -> tuple[int, dict]:
    (found,) = [(i, s) for i, s in enumerate(_steps()) if s.get("name") == name]
    return found


def test_the_compose_step_builds_the_pinned_tree_not_the_clone(
    tmp_path: Path,
) -> None:
    """Run the step's own script: what docker is handed is the staged tree."""
    pinned = "a" * 40
    workspace_root = tmp_path / "omni_workspace"
    checkout = tmp_path / "checkout"
    for tree, content in (
        (workspace_root / "omnimarket", "dev"),
        (checkout / "workspace" / "sibling-repos" / "omnimarket", "pinned"),
    ):
        tree.mkdir(parents=True)
        (tree / "Dockerfile.runtime").write_text("FROM scratch\n")
        (tree / "marker").write_text(content)
    (checkout / "workspace" / "sibling-vcs-provenance.json").write_text(
        json.dumps({"siblings": {"omnimarket": {"vcs_ref": pinned}}})
    )
    log = tmp_path / "docker.log"
    docker = tmp_path / "bin" / "docker"
    docker.parent.mkdir()
    docker.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = buildx ]; then\n'
        '  for last in "$@"; do :; done\n'
        f'  cat "$last/marker" > {log}\n'
        "fi\n"
    )
    docker.chmod(0o755)
    _, step = _named(_COMPOSE)
    values = {
        "${{ steps.stage-siblings.outputs.workspace_root }}": str(workspace_root),
        "${{ steps.meta.outputs.tags }}": "candidate:tag",
    }
    env = dict(os.environ, PATH=f"{docker.parent}{os.pathsep}{os.environ['PATH']}")
    for key, value in step["env"].items():
        for expression, replacement in values.items():
            value = value.replace(expression, replacement)
        env[key] = value
    subprocess.run(["bash", "-c", step["run"]], cwd=checkout, env=env, check=True)
    assert log.read_text() == "pinned"


def test_the_workflow_refuses_before_it_scans_or_pushes() -> None:
    index, step = _named(_REFUSE)
    assert _named(_COMPOSE)[0] < index
    assert index < _named("Run Trivy vulnerability scanner")[0]
    assert index < _named("Push candidate image to Amazon ECR")[0]
    assert step["env"]["PINNED_REPO"] == "${{ inputs.pinned_repo }}"
    assert step["env"]["PINNED_REVISION"] == "${{ inputs.pinned_revision }}"
    assert step["env"]["CANDIDATE_IMAGE"] == "${{ steps.meta.outputs.tags }}"
    assert (
        step["env"]["CLONES_ROOT"]
        == "${{ steps.stage-siblings.outputs.workspace_root }}"
    )
    assert _CHECKER in step["run"]
    assert "if" not in step and "continue-on-error" not in step


def test_the_lock_preflight_reads_the_staged_tree() -> None:
    """A CONSUMER_LOCK naming the clone would compare the pin with dev's lock."""
    _, step = _named("Stage workspace sibling trees into the build context")
    assert "CONSUMER_LOCK" not in step["env"]
