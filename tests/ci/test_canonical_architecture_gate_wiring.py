# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The canonical architecture ratchet runs in a job CI Summary requires, and as one check-only hook (OMN-28642).

The hook command runs here, as committed, on a throwaway repository: a planted shared module is
refused with its file, line, rule and canonical place, and a handler its contract names is accepted.
It runs as on a lab host, whose workspace holds another omnimarket commit than the pinned one.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)

# The hook runs omnimarket from its tag: on an empty cache its first run fetches and builds it, which
# can take longer than the 60 s a test split gives a test (OMN-24568). A mark outranks `--timeout`.
pytestmark = [pytest.mark.unit, pytest.mark.timeout(300)]

ROOT = Path(__file__).resolve().parents[2]
JOB = "canonical-file-shape"
FACTS = "node_canonical_architecture_facts_effect"
CHECK = "node_canonical_architecture_check_compute"
PIN = re.compile(r"omnimarket @ git\+[^@\"]*/omnimarket(?:\.git)?@([0-9A-Za-z-]+)")


def _hook() -> dict[str, object]:
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    (hook,) = [
        hook
        for repo in config["repos"]
        for hook in repo["hooks"]
        if str(hook["id"]).startswith("canonical-architecture-")
    ]
    return hook


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=canary", "-c", "user.email=canary@example.com", *args],
        cwd=repo,
        env=scrub_git_location_env(),
        capture_output=True,
        check=True,
    )


def _judge(tmp_path: Path, files: dict[str, str]) -> subprocess.CompletedProcess[str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "dev")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "base")
    _git(repo, "update-ref", "refs/remotes/origin/dev", "HEAD")
    for name, text in files.items():
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    workspace = tmp_path / "workspace"
    (workspace / "omnimarket").mkdir(parents=True)
    _git(workspace / "omnimarket", "init", "-q", "-b", "dev")
    _git(workspace / "omnimarket", "commit", "-q", "--allow-empty", "-m", "another")
    return subprocess.run(
        shlex.split(str(_hook()["entry"])),
        cwd=repo,
        env={**scrub_git_location_env(), "OMNIBASE_PATH": str(workspace)},
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_required_job_runs_the_check_against_the_merge_base() -> None:
    jobs = yaml.safe_load(
        (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    )["jobs"]
    (step,) = [s for s in jobs[JOB]["steps"] if f"node {CHECK} " in s.get("run", "")]
    assert "if" not in step
    assert "continue-on-error" not in step
    assert step["env"]["BASE"] == (
        "${{ github.base_ref && format('origin/{0}', github.base_ref) || github.event.merge_group.base_sha || 'origin/dev' }}"
    )
    assert "pull_request.created_at" in step["env"]["OPENED_AT"]
    assert "merge_group.head_ref" in step["env"]["QUEUE_REF"]
    assert '"opened_at"' in step["run"]
    assert step["run"].index(f"node {FACTS} ") < step["run"].index(f"node {CHECK} ")
    gate = (ROOT / "scripts/ci/ci_summary_gate.py").read_text(encoding="utf-8")
    assert f'"{jobs[JOB]["name"]}"' in gate
    # The job holds no pin of its own: it reads the hook's, and the read gives that very pin.
    hook_pins = set(PIN.findall(str(_hook()["entry"])))
    assert len(hook_pins) == 1
    assert PIN.findall(step["run"]) == []
    assert "omnimarket.git@${pin}" in step["run"]
    read = step["run"].split("python -c '", 1)[1].split("')\"", 1)[0]
    done = subprocess.run(
        [sys.executable, "-c", read],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert {done.stdout.strip()} == hook_pins


def test_one_hook_to_read_first_and_only_check() -> None:
    """One hook: a runner that starts hooks side by side would judge a facts file not yet written."""
    hook = _hook()
    entry = str(hook["entry"])
    assert entry.index(f" node {FACTS} ") < entry.index(f" node {CHECK} ")
    assert f'{FACTS} "$@" && ' in entry
    assert "|| true" not in entry
    assert hook["stages"] == ["pre-commit"]
    assert hook["pass_filenames"] is False


def test_a_planted_shared_module_is_refused(tmp_path: Path) -> None:
    done = _judge(
        tmp_path, {"src/pkg/utils/pick.py": "def pick(rows):\n    return rows[:3]\n"}
    )
    assert done.returncode == 1
    assert "src/pkg/utils/pick.py:1: [logic-outside-nodes] pick " in done.stderr
    assert "src/pkg/nodes/node_<name>/handlers/handler_<name>.py" in done.stderr
    assert "gets it from the container" in done.stderr


def test_a_handler_its_contract_names_is_accepted(tmp_path: Path) -> None:
    node = "src/pkg/nodes/node_pick_compute"
    done = _judge(
        tmp_path,
        {
            f"{node}/contract.yaml": "handler:\n  class: HandlerPick\n",
            f"{node}/handlers/handler_pick.py": "class HandlerPick:\n    def handle(self, rows):\n        return rows[:3]\n",
        },
    )
    assert done.returncode == 0, done.stderr


def test_a_slow_first_run_of_the_hook_is_no_failure(tmp_path: Path) -> None:
    """The hook's first run on an empty cache fetches and builds omnimarket at its tag (OMN-24568).

    A test split gives a test 60 s, and on 2027-01-01 two tests here passed that on dev and turned
    CI Summary red. Reproduced small: a `uv` that takes 3 s a call under a 2 s per-test limit.
    """
    slow = tmp_path / "bin" / "uv"
    slow.parent.mkdir()
    slow.write_text("#!/bin/sh\nsleep 3\n", encoding="utf-8")
    slow.chmod(0o755)
    env = scrub_git_location_env()
    env["PATH"] = f"{slow.parent}{os.pathsep}{env['PATH']}"
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            f"{__file__}::test_a_handler_its_contract_names_is_accepted",
            "--timeout=2",
            "--timeout-method=signal",
            "--no-cov",
            "-q",
            "-p",
            "no:cacheprovider",
            f"--basetemp={tmp_path / 'inner'}",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout


@pytest.mark.parametrize(
    ("named", "returncode"),
    [("HandlerPick", 0), ("HandlerPicked", 1)],
    ids=["the_named_class", "another_class"],
)
def test_a_shared_handler_needs_a_contract_that_names_its_class(
    tmp_path: Path, named: str, returncode: int
) -> None:
    """OMN-28714: the shared handlers folder is a handler's home when a node contract names it."""
    shared = "src/pkg/handlers/handler_pick.py"
    done = _judge(
        tmp_path,
        {
            "src/pkg/nodes/node_pick_compute/contract.yaml": (
                f"handler:\n  module: pkg.handlers.handler_pick\n  class: {named}\n"
            ),
            shared: "class HandlerPick:\n    def handle(self, rows):\n        return rows[:3]\n",
        },
    )
    assert done.returncode == returncode, done.stderr
    assert (f"{shared}:2: [logic-outside-nodes] " in done.stderr) == bool(returncode)


@pytest.mark.live_contact(
    "tests/ci/fixtures/ci_live_contact/canonical_architecture_merged_change_omn28642.json"
)
def test_the_pinned_check_still_gives_the_recorded_answer(
    tmp_path: Path, recorded_response: dict[str, object]
) -> None:
    """A real merged change that grew an old file is refused with the recorded finding.

    The recording names the commit that gave the answer, so a moved pin needs a new recording.
    """
    provenance = recorded_response["_provenance"]
    assert isinstance(provenance, dict)
    (pin,) = set(PIN.findall(str(_hook()["entry"])))
    assert str(provenance["source"]).endswith(f"/omnimarket@{pin}")
    facts = tmp_path / ".onex_state/canonical_architecture/facts.json"
    facts.parent.mkdir(parents=True)
    facts.write_text(json.dumps(recorded_response["request"]), encoding="utf-8")
    # The check node alone, on the recorded facts: the hook's second command in the hook's own environment.
    command = shlex.split(str(_hook()["entry"]))
    command[-2] = command[-2].split(" && ", 1)[1]
    done = subprocess.run(
        command,
        cwd=tmp_path,
        env=scrub_git_location_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1
    answer = json.loads(
        (tmp_path / ".onex_state/workflow_result.json").read_text(encoding="utf-8")
    )
    assert answer["handler_result"] == recorded_response["response"]
