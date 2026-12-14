# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A newer release candidate closes the older open release PRs of the same repo.

The nightly cut job listed open PRs with ``--head`` of ONE branch, named with the
candidate version, so a newer candidate never saw the older release PRs.
omnimarket release bumps 0.4.333, 0.4.336, 0.4.341 and 0.4.344 stayed open and
red after 0.4.350 merged (OMN-18595, AC11).

The pure plan is tested directly and through the ``release-pr`` CLI; no network.

Test names carry the falsifier selector: ``release_pr_supersede``.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODULE = _REPO_ROOT / "scripts" / "ci" / "release_train.py"
_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "release-train-nightly.yml"
_CANDIDATE = "c" * 40


def _load() -> Any:
    name = "release_train_under_test_supersede"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _MODULE)
    if spec is None or spec.loader is None:
        msg = f"cannot load {_MODULE}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rt = _load()


def _branch_pr(number: int, version: str) -> Any:
    return rt.ModelReleaseBranchPr(
        number=number, branch=f"automation/release-{version}-omn-18595"
    )


def _plan(version: str, release_prs: list[Any]) -> Any:
    return rt.decide_release_pr(
        candidate_sha=_CANDIDATE,
        open_prs=[],
        remote_branch_sha="",
        version=version,
        release_prs=release_prs,
    )


def test_release_pr_supersede_closes_lower() -> None:
    """Two open release branches, the new one is 0.4.350: the lower one closes."""
    plan = _plan("0.4.350", [_branch_pr(7242, "0.4.333"), _branch_pr(7730, "0.4.350")])
    assert plan.action == rt.EnumReleasePrAction.OPEN
    assert [(p.number, p.branch) for p in plan.supersede] == [
        (7242, "automation/release-0.4.333-omn-18595")
    ]


def test_release_pr_supersede_compares_versions_numerically() -> None:
    plan = _plan("0.4.350", [_branch_pr(1, "0.4.99"), _branch_pr(2, "0.4.1000")])
    assert [p.number for p in plan.supersede] == [1]


def test_release_pr_supersede_ignores_other_branches() -> None:
    other = rt.ModelReleaseBranchPr(number=9, branch="automation/other-0.4.1")
    assert _plan("0.4.350", [other]).supersede == ()


def test_release_pr_supersede_none_without_release_prs() -> None:
    assert _plan("0.4.350", []).supersede == ()


def test_release_pr_supersede_refuse_closes_nothing() -> None:
    plan = rt.decide_release_pr(
        candidate_sha="not-a-sha",
        open_prs=[],
        remote_branch_sha="",
        version="0.4.350",
        release_prs=[_branch_pr(7242, "0.4.333")],
    )
    assert plan.action == rt.EnumReleasePrAction.REFUSE
    assert plan.supersede == ()


def test_release_pr_supersede_cli_dry_run_plans_one_close(tmp_path: Path) -> None:
    open_prs = tmp_path / "open.json"
    open_prs.write_text("[]", encoding="utf-8")
    release_prs = tmp_path / "release.json"
    release_prs.write_text(
        json.dumps(
            [
                {"number": 7242, "headRefName": "automation/release-0.4.333-omn-18595"},
                {"number": 7730, "headRefName": "automation/release-0.4.350-omn-18595"},
            ]
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(_MODULE),
            "release-pr",
            "--candidate-sha",
            _CANDIDATE,
            "--open-prs-file",
            str(open_prs),
            "--version",
            "0.4.350",
            "--release-prs-file",
            str(release_prs),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["supersede"] == [
        {"number": 7242, "branch": "automation/release-0.4.333-omn-18595"}
    ]


def test_release_pr_supersede_workflow_closes_with_comment() -> None:
    text = _WORKFLOW.read_text(encoding="utf-8")
    assert "--release-prs-file" in text
    assert "gh pr close" in text
    assert "superseded by" in text


def test_release_pr_supersede_shell_closes_with_new_pr_comment(tmp_path: Path) -> None:
    """The shipped close function runs ``gh pr close`` with the comment, per PR."""
    workflow = __import__("yaml").safe_load(_WORKFLOW.read_text(encoding="utf-8"))
    runs = [
        step["run"]
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if step.get("name") == "Open the release pull request"
    ]
    assert len(runs) == 1
    fn = (
        runs[0]
        .split("# begin close_superseded", 1)[1]
        .split("# end close_superseded", 1)[0]
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(
        "#!/usr/bin/env python3\nimport json, os, sys\n"
        "open(os.environ['GH_LOG'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n",
        encoding="utf-8",
    )
    gh.chmod(0o755)
    log = tmp_path / "gh.log"
    script = (
        "set -euo pipefail\n"
        'plan=\'{"supersede": [{"number": 7242, "branch": "b"}]}\'\n'
        f"{fn}\nclose_superseded '#7730'\n"
    )
    result = subprocess.run(
        ["bash", "-c", script],
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "GH_LOG": str(log),
            "TARGET_REPO": "omnimarket",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls == [
        [
            "pr",
            "close",
            "7242",
            "--repo",
            "OmniNode-ai/omnimarket",
            "--comment",
            "superseded by #7730",
        ]
    ]
