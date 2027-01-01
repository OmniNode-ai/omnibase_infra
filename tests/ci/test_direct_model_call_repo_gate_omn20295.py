# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A planted call is the one thing the gate refuses in these files (OMN-20295).

The files are the ones this change moved behind the embedding effect, plus the
modules it removed (scanned if they are present again). Each case holds only
those files, plants one chat-completions call in a handler that used to hold a
baseline entry, and runs both gate commands the repository declares: the
pre-commit hook's entry and the CI job's scan step. Each must refuse, the
planted call must be the only new site, and the planted file the only one named.

The whole-repository verdict is not judged here: the required CI job
"Direct Model Call Gate" scans every tracked file on each pull request.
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

pytestmark = [pytest.mark.unit]

ROOT = Path(__file__).resolve().parents[2]
_SRC = "src/omnibase_infra"
PLANTED = f"{_SRC}/nodes/node_vector_store_effect/handlers/handler_vector_search.py"
CHANGED = (
    PLANTED,
    f"{_SRC}/nodes/node_vector_store_effect/handlers/handler_vector_upsert.py",
    f"{_SRC}/nodes/node_llm_embedding_effect/handlers/"
    "handler_embedding_openai_compatible.py",
    f"{_SRC}/nodes/node_llm_embedding_effect/registry/"
    "registry_infra_llm_embedding_effect.py",
    f"{_SRC}/protocols/protocol_text_embedder.py",
    f"{_SRC}/runtime/util_container_wiring.py",
    f"{_SRC}/services/session_registry/decision_search.py",
)
REMOVED = (
    f"{_SRC}/services/service_auto_eval_runner.py",
    f"{_SRC}/services/session_registry/decision_embedder.py",
    f"{_SRC}/services/session_registry/decision_projector.py",
)
BASELINE = ".onex_ratchets/direct_model_call_baseline.yaml"
GATE_INPUTS = (
    BASELINE,
    ".pre-commit-config.yaml",
    ".github/workflows/direct-model-call.yml",
)
SAMPLE = ROOT / "tests" / "fixtures" / "direct_model_call" / "s5a.py.txt"
CI_PYTHON = 'uv run --no-project --with "$CORE_PIN" python'


def _git(tree: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=tree,
        check=True,
        capture_output=True,
        env=scrub_git_location_env(),
    )


def _planted_tree(destination: Path) -> Path:
    for name in (*CHANGED, *REMOVED, *GATE_INPUTS):
        if not (ROOT / name).is_file():
            continue
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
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


def test_the_baseline_lists_no_file_of_this_change() -> None:
    entries = yaml.safe_load((ROOT / BASELINE).read_text("utf-8"))["entries"]

    listed = {entry["path"] for entry in entries} & {*CHANGED, *REMOVED}

    assert not listed, sorted(listed)


def test_only_the_planted_call_is_refused(tmp_path: Path) -> None:
    tree = _planted_tree(tmp_path / "tree")
    env = scrub_git_location_env()
    env["VIRTUAL_ENV"] = sys.prefix
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"

    for name, command in (("hook", _hook_command()), ("ci", _ci_command())):
        result = subprocess.run(
            command,
            cwd=tree,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        output = result.stdout + result.stderr

        assert result.returncode == 1, f"{name}: {output[-4000:]}"
        assert "1 new direct model call site(s), 0 stale" in output, (
            f"{name}: {output[-4000:]}"
        )
        named = set(re.findall(r"[\w./-]+\.(?:py|sh|ya?ml)(?=:\d)", output))
        assert named == {PLANTED}, f"{name}: {output[-4000:]}"
