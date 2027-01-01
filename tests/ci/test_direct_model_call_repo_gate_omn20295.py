# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A planted call is the one thing this repository's gate refuses (OMN-20295).

A refusal of a planted call says nothing while the gate already refuses the
unplanted tree. Each case copies the tracked tree, plants one chat-completions
call in a handler that used to hold a baseline entry, and runs both gate commands
the repository declares: the pre-commit hook's entry and the CI job's scan step.
Each must refuse, and the planted file must be the only one it names. One copy
and two concurrent runs keep the case inside the hosted per-check time limit.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)

pytestmark = [pytest.mark.unit, pytest.mark.slow, pytest.mark.timeout(600)]

ROOT = Path(__file__).resolve().parents[2]
PLANTED = (
    "src/omnibase_infra/nodes/node_vector_store_effect/handlers/"
    "handler_vector_search.py"
)
SAMPLE = ROOT / "tests" / "fixtures" / "direct_model_call" / "s5a.py.txt"
CI_PYTHON = 'uv run --no-project --with "$CORE_PIN" python'


def _git(tree: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=tree,
        check=True,
        capture_output=True,
        text=True,
        env=scrub_git_location_env(),
    ).stdout


def _planted_copy(destination: Path) -> Path:
    for name in _git(ROOT, "ls-files", "-z").split("\0"):
        source = ROOT / name
        if not name or not (source.is_file() or source.is_symlink()):
            continue
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target, follow_symlinks=False)
    _git(destination, "init", "-q")
    _git(destination, "add", "-A", "-f")
    _git(destination, "commit", "-q", "--no-gpg-sign", "-m", "tree")
    _git(destination, "update-ref", "refs/remotes/origin/dev", "HEAD")
    planted = destination / PLANTED
    sample = SAMPLE.read_text("utf-8").replace("def ask(", "def planted_ask(")
    planted.write_text(planted.read_text("utf-8") + "\n\n" + sample)
    return destination


def _hook_command() -> list[str]:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text("utf-8"))
    (hook,) = [
        hook
        for repo in config["repos"]
        for hook in repo["hooks"]
        if hook["id"] == "check-direct-model-call"
    ]
    return [*shlex.split(hook["entry"]), *hook["args"]]


def _ci_command() -> list[str]:
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "direct-model-call.yml").read_text("utf-8")
    )
    (script,) = [
        step["run"]
        for step in workflow["jobs"]["direct-model-call"]["steps"]
        if step.get("name", "").startswith("Scan the repository")
    ]
    assert CI_PYTHON in script
    gate = workflow["env"]["GATE"]
    script = script.replace(CI_PYTHON, shlex.quote(sys.executable))
    return ["bash", "-c", f"export GATE={shlex.quote(gate)} BASE_REF=HEAD\n{script}"]


def test_only_the_planted_call_is_refused(tmp_path: Path) -> None:
    tree = _planted_copy(tmp_path / "tree")
    env = scrub_git_location_env()
    env["VIRTUAL_ENV"] = sys.prefix
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"

    running = {
        name: subprocess.Popen(
            command,
            cwd=tree,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for name, command in (("hook", _hook_command()), ("ci", _ci_command()))
    }

    for name, process in running.items():
        output, _ = process.communicate()
        assert process.returncode == 1, f"{name}: {output[-4000:]}"
        named = set(re.findall(r"[\w./-]+\.(?:py|sh|ya?ml)(?=:\d)", output))
        assert named == {PLANTED}, f"{name}: {output[-4000:]}"
