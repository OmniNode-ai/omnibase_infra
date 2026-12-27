# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The canonical architecture ratchet runs in a job CI Summary requires, and as check-only hooks (OMN-28642).

The two hook commands run here, as committed, on a throwaway repository: a planted shared module is
refused with its file, line, rule and canonical place, and a handler its contract names is accepted.
They run as on a lab host, whose workspace holds another omnimarket commit than the pinned one.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
JOB = "canonical-file-shape"
FACTS = "node_canonical_architecture_facts_effect"
CHECK = "node_canonical_architecture_check_compute"
PIN = re.compile(r"omnimarket @ git\+[^@\"]*/omnimarket(?:\.git)?@([0-9A-Za-z-]+)")


def _hooks() -> list[dict[str, object]]:
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    return [
        hook
        for repo in config["repos"]
        for hook in repo["hooks"]
        if str(hook["id"]).startswith("canonical-architecture-")
    ]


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
    for hook in _hooks():
        done = subprocess.run(
            shlex.split(str(hook["entry"])),
            cwd=repo,
            env={**scrub_git_location_env(), "OMNIBASE_PATH": str(workspace)},
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode:
            break
    return done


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
    hook_pins = [PIN.findall(str(hook["entry"])) for hook in _hooks()]
    assert hook_pins == [PIN.findall(step["run"])] * 2
    assert len(hook_pins[0]) == 1


def test_the_hooks_read_first_and_only_check() -> None:
    facts, check = _hooks()
    assert str(facts["entry"]).endswith(f" node {FACTS}")
    assert f" node {CHECK} --input " in str(check["entry"])
    for hook in (facts, check):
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
    (pin,) = PIN.findall(str(_hooks()[1]["entry"]))
    assert str(provenance["source"]).endswith(f"/omnimarket@{pin}")
    facts = tmp_path / ".onex_state/canonical_architecture/facts.json"
    facts.parent.mkdir(parents=True)
    facts.write_text(json.dumps(recorded_response["request"]), encoding="utf-8")
    done = subprocess.run(
        shlex.split(str(_hooks()[1]["entry"])),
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
