# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The candidate workflow's own steps, on real images (OMN-17057).

The compose step, the refusal step and the push step run as the workflow has
them, in its order, over a small staged tree: docker builds and reads real
images. A tree that holds the pinned omnimarket commit reaches the push; a tree
that holds another commit is refused before it. ``docker push`` is recorded and
never sent, and nothing logs in to a registry.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "build-workspace-candidate-runtime.yml"
# The steps that decide what is built and whether it is pushed.
STEP_PREFIXES = (
    "Compose the omnimarket layer",
    "Refuse an image that does not hold the pinned commit",
    "Push candidate image",
)
BASE_DOCKERFILE = "FROM python:3.12-slim\nRUN python -m venv --without-pip /app/.venv\n"
SITE = "/app/.venv/lib/python3.12/site-packages"
MARKET_DOCKERFILE = f"""\
ARG INFRA_RUNTIME_IMAGE
FROM ${{INFRA_RUNTIME_IMAGE}}
ARG OMNIMARKET_VCS_REF
COPY src/omnimarket {SITE}/omnimarket
RUN mkdir {SITE}/omnimarket-0.0.0.dist-info \\
 && printf 'Metadata-Version: 2.1\\nName: omnimarket\\nVersion: 0.0.0\\n' \\
    > {SITE}/omnimarket-0.0.0.dist-info/METADATA \\
 && printf '{{"per_repo_vcs_provenance":{{"siblings":{{"omnimarket":{{"vcs_ref":"%s"}}}}}}}}' \\
    "${{OMNIMARKET_VCS_REF}}" > /app/build-provenance.json
"""


def _run(*args: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(args), capture_output=True, text=True, check=False, timeout=600, **kwargs
    )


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


@pytest.fixture(scope="module")
def base_image(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """A small stand-in for the runtime image the compose step layers onto."""
    if shutil.which("docker") is None or _run("docker", "info").returncode != 0:
        if os.environ.get("CI"):
            pytest.fail("no docker daemon")
        pytest.skip("no docker daemon")
    context = tmp_path_factory.mktemp("base")
    (context / "Dockerfile").write_text(BASE_DOCKERFILE)
    tag = f"omn17057-base:{uuid.uuid4().hex[:10]}"
    built = _run("docker", "build", "--tag", tag, str(context))
    assert built.returncode == 0, built.stderr
    try:
        yield tag
    finally:
        _run("docker", "rmi", "--force", tag)


def _workflow_steps() -> list[dict[str, Any]]:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["build-workspace-candidate"]["steps"]
    return [
        step for step in steps if str(step.get("name", "")).startswith(STEP_PREFIXES)
    ]


def _fill(text: str, expressions: dict[str, str]) -> str:
    for expression, value in expressions.items():
        text = text.replace("${{ " + expression + " }}", value)
    assert "${{" not in text, text
    return text


@pytest.mark.parametrize("staged", ["pinned", "another"])
def test_only_the_pinned_omnimarket_tree_reaches_the_push(
    tmp_path: Path, base_image: str, staged: str
) -> None:
    # The sibling clone stays on dev, one commit past the pin.
    workspace_root = tmp_path / "omni_workspace"
    clone = workspace_root / "omnimarket"
    package = clone / "src" / "omnimarket"
    package.mkdir(parents=True)
    (clone / "Dockerfile.runtime").write_text(MARKET_DOCKERFILE)
    (package / "__init__.py").write_text("")
    (package / "handler.py").write_text("VALUE = 'pinned'\n")
    _git(clone, "init", "-q")
    _git(clone, "add", ".")
    _git(clone, "commit", "-qm", "pinned")
    pinned = _git(clone, "rev-parse", "HEAD")

    checkout = tmp_path / "checkout"
    tree = checkout / "workspace" / "sibling-repos" / "omnimarket"
    if staged == "pinned":
        shutil.copytree(clone, tree, ignore=shutil.ignore_patterns(".git"))
    (package / "handler.py").write_text("VALUE = 'dev'\n")
    _git(clone, "commit", "-qam", "dev")
    if staged == "another":
        shutil.copytree(clone, tree, ignore=shutil.ignore_patterns(".git"))
    (checkout / "workspace" / "sibling-vcs-provenance.json").write_text(
        json.dumps({"siblings": {"omnimarket": {"vcs_ref": pinned}}})
    )
    (checkout / "src").symlink_to(REPO_ROOT / "src")

    real_docker = shutil.which("docker")
    pushed = tmp_path / "pushed.log"
    wrapper = tmp_path / "bin" / "docker"
    wrapper.parent.mkdir()
    wrapper.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = push ]; then echo "$2" >> "{pushed}"; exit 0; fi\n'
        f'if [ "$1" = login ]; then exit 97; fi\n'
        f'exec "{real_docker}" "$@"\n'
    )
    wrapper.chmod(0o755)

    candidate = f"omn17057-candidate:{uuid.uuid4().hex[:10]}"
    assert _run("docker", "tag", base_image, candidate).returncode == 0
    expressions = {
        "steps.stage-siblings.outputs.workspace_root": str(workspace_root),
        "steps.meta.outputs.tags": candidate,
        "inputs.pinned_repo": "omnimarket",
        "inputs.pinned_revision": pinned,
    }
    failed: str | None = None
    output = ""
    try:
        for step in _workflow_steps():
            # A step without a status function runs only after success.
            assert step.get("if", "success()") == "success()", step["name"]
            env = dict(
                os.environ,
                PATH=f"{wrapper.parent}{os.pathsep}{os.environ['PATH']}",
            )
            for key, value in step.get("env", {}).items():
                env[key] = _fill(str(value), expressions)
            result = _run(
                "bash", "-c", _fill(step["run"], expressions), cwd=checkout, env=env
            )
            output += result.stdout + result.stderr
            if result.returncode != 0:
                failed = step["name"]
                break
    finally:
        _run("docker", "rmi", "--force", candidate, f"{candidate}-infra")

    if staged == "pinned":
        assert failed is None, output
        assert f"verified in the finished image: omnimarket at {pinned}" in output
        assert pushed.read_text().split() == [candidate]
    else:
        assert not pushed.exists(), "another commit's image reached the push"
        assert failed is not None, output
        assert failed.startswith("Refuse an image"), output
        assert f"omnimarket: expected {pinned}" in output
