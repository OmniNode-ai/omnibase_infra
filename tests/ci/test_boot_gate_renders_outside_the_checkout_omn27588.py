# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27588: the boot gate renders its CI-only Secrets in a copy of the commit, never in the checkout.

The manifests' renderer fills tracked files in place, and refuses to do so in a git checkout. These
tests run the workflow step's own script against a small repository with a stand-in renderer.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/deliver-dev-candidate-to-staging.yml"
DIGEST = "sha256:" + "a" * 64
IMAGE = "registry.example/omninode-runtime"

RECORDING = ROOT / "tests/ci/fixtures/boot_gate_renderer_omn27588.json"

# Replays the recorded renderer: refuses a checkout with its message and exit code, fills a copy.
RENDERER = """
import json, pathlib, sys
here = pathlib.Path(__file__).resolve().parent
recorded = json.loads((here / "recording.json").read_text())
assert sys.argv[1:] == recorded["renderer_arguments"], sys.argv
for parent in here.parents:
    marker = parent / ".git"
    if marker.is_file() or (marker / "HEAD").is_file():
        refusal = recorded["in_a_checkout"]
        sys.stderr.write(refusal["stderr"].replace("{checkout}", str(parent)))
        sys.exit(refusal["exit_code"])
(here / "ci-secrets/example.properties").write_text("PASSWORD=filled-stand-in\\n")
"""

# `kubectl kustomize <dir>`: print the two files the render is made of.
KUBECTL = """#!/bin/sh
[ "$1" = kustomize ] || exit 64
cat "$2/ci-secrets/example.properties" "$2/kustomization.yaml"
"""


def _render_step() -> tuple[str, str, str]:
    """The step's script, the checkout it starts in, and the overlay folder."""
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    ((script, overlay),) = [
        (str(step["run"]), str(job["env"]["LAB_OVERLAY"]))
        for job in jobs.values()
        for step in job.get("steps", [])
        if step.get("id") == "render"
    ]
    start = re.search(r"^cd (\S+)$", script, re.MULTILINE)
    assert start is not None
    return script, start.group(1), overlay


CHECKOUT, OVERLAY = _render_step()[1:]


def _git(repo: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    return subprocess.run(
        ["git", "-C", str(repo), *identity, *args],
        check=True,
        capture_output=True,
        text=True,
        env=scrub_git_location_env(os.environ),
    ).stdout


@pytest.fixture
def recorded_response() -> dict[str, Any]:
    recording: dict[str, Any] = json.loads(RECORDING.read_text())
    return recording


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    overlay = workspace / CHECKOUT / OVERLAY
    (overlay / "ci-secrets").mkdir(parents=True)
    (overlay / "render_ci_secrets.py").write_text(RENDERER)
    (overlay / "recording.json").write_text(RECORDING.read_text())
    (overlay / "ci-secrets/example.properties").write_text("PASSWORD=${PLACEHOLDER}\n")
    (overlay / "kustomization.yaml").write_text("resources: []\n")
    repo = workspace / CHECKOUT
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "--no-gpg-sign", "-m", "stand-ins")
    (workspace / "omnibase_infra").symlink_to(ROOT)
    # lab hosts hold an empty .git folder in the temp folder (OMN-27588 AC13).
    (tmp_path / ".git").mkdir()
    (tmp_path / "temp").mkdir()
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/kubectl").write_text(KUBECTL)
    (tmp_path / "bin/kubectl").chmod(0o755)
    return workspace


def _run(workspace: Path) -> tuple[subprocess.CompletedProcess[str], Path]:
    base = workspace.parent
    render = base / "render.yaml"
    script = _render_step()[0]
    target = re.search(r"> (/\S+\.yaml)$", script, re.MULTILINE)
    assert target is not None
    script = script.replace(target.group(1), str(render))
    result = subprocess.run(
        ["bash", "-c", script],
        cwd=workspace,
        env={
            **scrub_git_location_env(os.environ),
            "PATH": f"{base / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_WORKSPACE": str(workspace),
            "RUNNER_TEMP": str(base / "temp"),
            "LAB_OVERLAY": OVERLAY,
            "IMAGE_REF": f"{IMAGE}@{DIGEST}",
            "IMAGE_DIGEST": DIGEST,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return result, render


@pytest.mark.unit
def test_the_step_renders_filled_values_and_the_pinned_digest(workspace: Path) -> None:
    result, render = _run(workspace)
    assert result.returncode == 0, result.stderr
    assert "PASSWORD=filled-stand-in" in render.read_text()
    assert DIGEST in render.read_text()


@pytest.mark.unit
@pytest.mark.live_contact("tests/ci/fixtures/boot_gate_renderer_omn27588.json")
def test_the_checkout_stays_as_committed(
    workspace: Path, recorded_response: dict[str, Any]
) -> None:
    result, _ = _run(workspace)
    assert "refusing to write" in recorded_response["in_a_checkout"]["stderr"]
    copy = recorded_response["in_a_copy_of_the_commit"]
    assert result.returncode == copy["exit_code"], result.stderr
    changed = _git(workspace / CHECKOUT, "status", "--porcelain").splitlines()
    assert len(changed) == copy["changed_files_in_the_checkout"]
