# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26671: the arming workflow asks the proof gate node and only reports its answer.

The behaviour tests run the step's own script with a stand-in ``gh`` and node package.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOW = next(
    parent / ".github" / "workflows" / "auto-merge.yml"
    for parent in Path(__file__).resolve().parents
    if (parent / ".github" / "workflows" / "auto-merge.yml").is_file()
)
HEAD = "a" * 40
ASK = "Ask the proof gate node (report only)"
FETCH = "Fetch the proof gate node (report only)"

GH = """#!/usr/bin/env bash
case "$*" in
  *"api graphql"*) cat "$STUB_DIR/pages.json" ;;
  *"/files"*) echo src/module.py ;;
  *"pr view"*) cat "$STUB_DIR/head_after" ;;
  *) echo "unexpected gh call: $*" >&2; exit 9 ;;
esac
"""

NODE = """import os, pathlib, sys
stub = pathlib.Path(os.environ["STUB_DIR"])
(stub / "argv").write_text(" ".join(sys.argv[1:]))
sys.stdout.write((stub / "answer.json").read_text())
"""


def _steps() -> list[dict[str, Any]]:
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    steps: list[dict[str, Any]] = jobs["auto-merge"]["steps"]
    return steps


def _step(name: str) -> dict[str, Any]:
    found = [s for s in _steps() if s.get("name") == name]
    assert len(found) == 1, name
    return found[0]


def _page(*, draft: bool, fork: bool, total: int) -> dict[str, Any]:
    comments = {
        "totalCount": total,
        "pageInfo": {"hasNextPage": False, "endCursor": "c"},
        "nodes": [],
    }
    pull = {
        "headRefOid": HEAD,
        "baseRefName": "dev",
        "isDraft": draft,
        "isCrossRepository": fork,
        "body": "",
        "author": {"login": "change-author"},
        "comments": comments,
    }
    return {"data": {"repository": {"pullRequest": pull}}}


def _script(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _ask(
    tmp_path: Path,
    answer: str,
    *,
    draft: bool = False,
    fork: bool = False,
    total: int = 0,
    head_after: str = HEAD,
) -> str:
    tmp_path.mkdir(exist_ok=True)
    stub = tmp_path / "stub"
    workspace = tmp_path / "workspace"
    package = workspace / ".proof-gate-node" / "src" / "omnimarket" / "nodes"
    node = package / "node_landing_proof_gate_compute"
    node.mkdir(parents=True)
    stub.mkdir()
    for folder in (package.parent, package, node):
        (folder / "__init__.py").write_text("")
    (node / "__main__.py").write_text(NODE)
    _script(stub / "gh", GH)
    _script(stub / "python3", f'#!/usr/bin/env bash\nexec "{sys.executable}" "$@"\n')
    (stub / "answer.json").write_text(answer)
    (stub / "head_after").write_text(head_after + "\n")
    (stub / "pages.json").write_text(
        json.dumps(_page(draft=draft, fork=fork, total=total))
    )
    script = tmp_path / "step.sh"
    script.write_text(str(_step(ASK)["run"]))
    done = subprocess.run(
        [str(shutil.which("bash")), "-e", str(script)],
        cwd=workspace,
        env={
            **os.environ,
            "PATH": f"{stub}{os.pathsep}{os.environ['PATH']}",
            "STUB_DIR": str(stub),
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_WORKSPACE": str(workspace),
            "PR": "7",
            "REPO": "example-org/example",
            "GH_TOKEN": "unused",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def _answer(verdict: str, *codes: str) -> str:
    return json.dumps({"answer": verdict, "reasons": [{"code": c} for c in codes]})


def test_control_a_proven_answer_is_a_notice_and_no_refusal(tmp_path: Path) -> None:
    out = _ask(tmp_path, _answer("PROVEN"))
    assert f"::notice title=proof-gate-report::repo=example pr=7 head={HEAD}" in out
    assert "proof-gate-refusal::" not in out
    argv = (tmp_path / "stub" / "argv").read_text()
    assert f"--head {HEAD}" in argv
    assert "--no-ledger" in argv


def test_a_draft_answer_is_counted_as_a_refusal_with_its_reasons(
    tmp_path: Path,
) -> None:
    out = _ask(tmp_path, _answer("DRAFT", "lab_line_missing", "known_bad_missing"))
    assert (
        f"::warning title=proof-gate-refusal::repo=example pr=7 head={HEAD} "
        "reasons=lab_line_missing,known_bad_missing" in out
    )


@pytest.mark.parametrize(
    ("answer", "read"),
    [
        ("", {}),
        ("not json", {}),
        (_answer("PROVEN"), {"total": 3}),
        (_answer("PROVEN"), {"head_after": "b" * 40}),
    ],
    ids=["no_answer", "unreadable_answer", "incomplete_comments", "head_moved"],
)
def test_what_cannot_be_read_is_unread_and_never_proven(
    tmp_path: Path, answer: str, read: dict[str, Any]
) -> None:
    out = _ask(tmp_path, answer, **read)
    assert "::warning title=proof-gate-unread::" in out
    assert "proof-gate-report::" not in out


def test_a_draft_pull_request_is_not_asked_about(tmp_path: Path) -> None:
    out = _ask(tmp_path, _answer("DRAFT"), draft=True)
    assert "::warning" not in out
    assert not (tmp_path / "stub" / "argv").exists()


def test_a_change_from_a_fork_is_a_refusal(tmp_path: Path) -> None:
    out = _ask(tmp_path, _answer("PROVEN"), fork=True)
    assert "reasons=from_a_fork" in out


def test_the_report_cannot_fail_or_gate_the_job() -> None:
    assert _step(ASK)["continue-on-error"] is True
    assert _step(FETCH)["continue-on-error"] is True
    for step in _steps():
        if "(report only)" not in str(step.get("name")):
            assert "proof_gate" not in yaml.safe_dump(step), step.get("name")


def test_the_node_is_read_at_a_pinned_dev_merge_tag() -> None:
    fetch = _step(FETCH)["with"]
    assert fetch["repository"] == "OmniNode-ai/omnimarket"
    assert re.fullmatch(r"dev-\d{14}-[0-9a-f]{12}", fetch["ref"])


def test_the_report_runs_before_the_arming_step() -> None:
    names = [s.get("name") for s in _steps()]
    assert names.index(ASK) < names.index("Enable auto-merge")


@pytest.mark.live_contact("tests/fixtures/omn26671/proof_gate_node_answers.json")
def test_the_recorded_node_answers_are_reported(
    tmp_path: Path, recorded_response: dict[str, Any]
) -> None:
    good = _ask(tmp_path / "good", recorded_response["known_good"]["stdout"])
    bad = _ask(tmp_path / "bad", recorded_response["known_bad"]["stdout"])
    assert "title=proof-gate-report::" in good
    assert "proof-gate-refusal::" not in good
    assert "title=proof-gate-refusal::" in bad
    assert "reasons=lab_line_missing" in bad
