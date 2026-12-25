# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A commit or push of one file runs the checks of that file (OMN-26925).

Measured 2026-12-14 on a lab host at load 50-100, one changed handler file: 161 s of
commit hooks and, at push, 154 s for ``check-direct-model-call`` and 55 s for
``check-node-boundary-imports``. Two whole-repository scans ran at every push beside
a CI job that runs the same module and baseline; ``normalization-symmetry`` and
``onex-validate-naming`` ran for changes they never read; a cold ``mypy`` took
minutes in every new worktree; a contract gate parsed every contract with the
pure-Python YAML loader.

A scan leaves the local stages only while a CI job runs the same module and baseline
as a strict CI Summary row. No check is removed or widened.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)
from scripts.ci.ci_summary_gate import EXPECTED_EXTERNAL_CONTEXTS, STRICT_GATE_JOBS
from tests.ci.test_draft_runs_nothing_omn26815 import DRAFT_IF

pytestmark = [pytest.mark.unit]

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_STAGES = {"pre-commit", "commit", "pre-push", "push"}

# hook id -> (workflow file, job id, the module both run, the baseline both read)
CI_ONLY_SCANS = {
    "check-node-boundary-imports": (
        ".github/workflows/ci.yml",
        "node-boundary-imports",
        "omnibase_core.nodes.node_boundary_import_check_compute.runtime_node_boundary_import_check",
        ".onex_ratchets/node_boundary_import_baseline.yaml",
    ),
    "check-direct-model-call": (
        ".github/workflows/direct-model-call.yml",
        "direct-model-call",
        "omnibase_core.nodes.node_direct_model_call_check_effect.runtime_direct_model_call",
        ".onex_ratchets/direct_model_call_baseline.yaml",
    ),
}


def _yaml(name: str) -> dict[str, Any]:
    loaded = yaml.safe_load((REPO_ROOT / name).read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _hooks() -> dict[str, dict[str, Any]]:
    config = _yaml(".pre-commit-config.yaml")
    return {h["id"]: h for repo in config["repos"] for h in repo["hooks"]}


@pytest.mark.parametrize("hook_id", sorted(CI_ONLY_SCANS))
def test_a_scan_that_left_the_local_stages_is_a_strict_ci_job(hook_id: str) -> None:
    workflow, job_id, module, baseline = CI_ONLY_SCANS[hook_id]
    hook = _hooks()[hook_id]
    job = _yaml(workflow)["jobs"][job_id]
    workflow_text = (REPO_ROOT / workflow).read_text(encoding="utf-8")
    local = f"{hook['entry']} {hook.get('args')}"

    assert not LOCAL_STAGES & set(hook["stages"])
    assert module in local
    assert module in workflow_text
    assert baseline in workflow_text
    assert (REPO_ROOT / baseline).is_file()
    if hook_id == "check-direct-model-call":
        assert baseline in local
    # A strict CI Summary row: a skipped or cancelled conclusion fails it.
    assert job["name"] in (*STRICT_GATE_JOBS, *EXPECTED_EXTERNAL_CONTEXTS)
    assert job["if"] == DRAFT_IF


def _matches(hook: dict[str, Any], path: str) -> bool:
    if hook.get("always_run"):
        return True
    excluded = re.search(hook.get("exclude", "^$"), path)
    return bool(re.search(hook.get("files", ""), path)) and not excluded


def test_normalization_symmetry_runs_for_the_tree_it_reads() -> None:
    hook = _hooks()["normalization-symmetry"]
    assert not hook.get("always_run", True)
    assert _matches(hook, "src/omnibase_infra/runtime/service_kernel.py")
    assert not _matches(hook, "contracts/OMN-1.yaml")


def test_naming_validation_runs_for_the_tree_it_reads() -> None:
    hook = _hooks()["onex-validate-naming"]
    assert _matches(hook, "src/omnibase_infra/handlers/handler_x.py")
    assert _matches(hook, "scripts/validation/validate_naming.py")
    assert not _matches(hook, "tests/ci/test_x.py")
    assert not _matches(hook, "contracts/OMN-1.yaml")


def test_the_contract_id_gate_reads_contracts_with_the_libyaml_loader() -> None:
    source = (
        REPO_ROOT / "tests/ci/test_contract_dod_evidence_id_length_omn17427.py"
    ).read_text(encoding="utf-8")
    assert "CSafeLoader" in source
    assert "yaml.safe_load(" not in source
    assert yaml.__with_libyaml__
    assert yaml.load("a: [1, b]", Loader=yaml.CSafeLoader) == yaml.safe_load(
        "a: [1, b]"
    )


# A stand-in for `uv run mypy`: it reports whether the worktree had a cache to start
# from, leaves one, and fails when the tree holds a file named `bad`.
_FAKE_UV = """#!/bin/sh
[ -f .mypy_cache/meta ] && echo seeded >> "$RUN_LOG" || echo cold >> "$RUN_LOG"
mkdir -p .mypy_cache && echo x > .mypy_cache/meta
[ ! -e bad ] || exit 3
"""


def _type_check(worktree: Path, tools: Path, log: Path) -> int:
    env = scrub_git_location_env(os.environ)
    env.update(PATH=f"{tools}{os.pathsep}{env['PATH']}", RUN_LOG=str(log))
    argv = [*shlex.split(_hooks()["mypy-type-check"]["entry"]), "x.py"]
    return subprocess.run(argv, cwd=worktree, env=env, check=False).returncode


def test_a_new_worktree_starts_the_type_check_from_the_last_passing_cache(
    tmp_path: Path,
) -> None:
    tools, log = tmp_path / "tools", tmp_path / "runs.log"
    tools.mkdir()
    (tools / "uv").write_text(_FAKE_UV, encoding="utf-8")
    (tools / "uv").chmod(0o755)
    clone = tmp_path / "clone"

    def git(*args: str) -> None:
        identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
        subprocess.run(
            ["git", *identity, *args],
            cwd=clone,
            env=scrub_git_location_env(os.environ),
            check=True,
        )

    clone.mkdir()
    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "seed")
    for name in ("failing", "first", "second"):
        git("worktree", "add", "-q", "--detach", str(tmp_path / name))
    seed = clone / ".git" / "onex-mypy-cache.tar"

    (tmp_path / "failing" / "bad").touch()
    assert _type_check(tmp_path / "failing", tools, log) == 3  # the verdict is mypy's
    assert not seed.exists()  # a failing run never becomes another worktree's start
    assert _type_check(tmp_path / "first", tools, log) == 0
    assert seed.is_file()
    assert _type_check(tmp_path / "second", tools, log) == 0
    assert log.read_text().split() == ["cold", "cold", "seeded"]
    assert sorted(p.name for p in seed.parent.glob("onex-mypy-cache*")) == [seed.name]
    seed.write_text("not an archive", encoding="utf-8")
    git("worktree", "add", "-q", "--detach", str(tmp_path / "third"))
    assert (
        _type_check(tmp_path / "third", tools, log) == 0
    )  # a broken seed costs time only
    assert log.read_text().split()[-1] == "cold"
