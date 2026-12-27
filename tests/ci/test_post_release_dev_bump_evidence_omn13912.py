# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The post-release bump writes its own evidence (OMN-28607, gate OMN-13912).

The repository evidence gate refuses a change whose contract items are all
carried from the merge base, and refuses one that changes no test file. The
release job therefore writes both: a test of the release it disarms, and the
contract item that runs it. Each case builds a tree at the released version,
runs the job's steps, then runs the written test at the base and at the head.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.handlers.handler_post_release_dev_bump import (
    HandlerPostReleaseDevBump,
)
from omnibase_infra.models.model_post_release_dev_bump_request import (
    ModelPostReleaseDevBumpRequest,
)
from omnibase_infra.models.model_post_release_dev_bump_result import (
    ModelPostReleaseDevBumpResult,
)
from scripts.ci.post_release_dev_bump import (
    apply_decision,
    decide,
    read_project_version,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
NODE = "node_post_release_dev_bump_effect"
NODE_CONTRACT = REPO_ROOT / "src" / "omnibase_infra" / "nodes" / NODE / "contract.yaml"
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"
CONTRACT = "contracts/OMN-13912.yaml"
BUMP_TEST = "tests/ci/test_dev_ahead_of_published_omn13912.py"
ITEM_ID = "dod-omn13912-bump-release-identity"


def _tree(root: Path, version: str) -> Path:
    (root / "contracts").mkdir(parents=True)
    shutil.copy(REPO_ROOT / CONTRACT, root / CONTRACT)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "omnibase-infra"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    _lock(root, version)
    return root


def _lock(root: Path, version: str) -> None:
    (root / "uv.lock").write_text(
        f'[[package]]\nname = "omnibase-infra"\nversion = "{version}"\n'
        'source = { editable = "." }\n',
        encoding="utf-8",
    )


def _bump(root: Path, released: str) -> None:
    """The release job's order: rewrite the version, re-lock, write the evidence."""
    pyproject = root / "pyproject.toml"
    decision = decide(read_project_version(pyproject), released)
    if not apply_decision(pyproject, decision):
        return
    _lock(root, decision.target_version)
    result = _write_evidence(root, released)
    assert result.success, result.error_message


def _write_evidence(root: Path, released: str) -> ModelPostReleaseDevBumpResult:
    request = ModelPostReleaseDevBumpRequest(
        released_version=released, repo_root=str(root)
    )
    return asyncio.run(HandlerPostReleaseDevBump().handle(request))


def _run_bump_test(root: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(root / BUMP_TEST),
            "--rootdir",
            str(root),
            "-c",
            os.devnull,
            "-q",
            "-p",
            "no:randomly",
            "-p",
            "no:cacheprovider",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=root,
        env=env,
    )


def _contract(root: Path) -> dict[str, Any]:
    loaded = yaml.safe_load((root / CONTRACT).read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _bump_items(root: Path) -> list[dict[str, Any]]:
    return [item for item in _contract(root)["dod_evidence"] if item["id"] == ITEM_ID]


def test_the_written_evidence_fails_at_the_base_and_passes_at_the_head(
    tmp_path: Path,
) -> None:
    head = _tree(tmp_path / "head", "0.99.1")
    _bump(head, "v0.99.1")

    # The gate's control: the base product with the head's test and contract.
    base = _tree(tmp_path / "base", "0.99.1")
    shutil.copy(head / CONTRACT, base / CONTRACT)
    (base / BUMP_TEST).parent.mkdir(parents=True)
    shutil.copy(head / BUMP_TEST, base / BUMP_TEST)

    at_base = _run_bump_test(base)
    at_head = _run_bump_test(head)
    assert at_base.returncode == 1, at_base.stdout + at_base.stderr
    assert at_head.returncode == 0, at_head.stdout + at_head.stderr


def test_the_contract_item_runs_the_written_test_and_keeps_the_others(
    tmp_path: Path,
) -> None:
    root = _tree(tmp_path / "tree", "0.99.1")
    before = _contract(root)
    _bump(root, "v0.99.1")
    after = _contract(root)

    [item] = _bump_items(root)
    assert item["binds_ac"] == ["AC2"]
    [check] = item["checks"]
    assert check["check_type"] == "test_passes"
    assert BUMP_TEST in check["check_value"].split()
    assert [i for i in after["dod_evidence"] if i["id"] != ITEM_ID] == [
        i for i in before["dod_evidence"] if i["id"] != ITEM_ID
    ]
    assert {k: v for k, v in after.items() if k != "dod_evidence"} == {
        k: v for k, v in before.items() if k != "dod_evidence"
    }


def test_the_next_release_changes_the_item_and_does_not_add_a_second(
    tmp_path: Path,
) -> None:
    root = _tree(tmp_path / "tree", "0.99.1")
    _bump(root, "v0.99.1")
    first_item = _bump_items(root)
    first_test = (root / BUMP_TEST).read_text(encoding="utf-8")
    _bump(root, "v0.99.2")

    [second_item] = _bump_items(root)
    # An unchanged item counts as carried evidence, which the gate refuses.
    assert [second_item] != first_item
    assert (root / BUMP_TEST).read_text(encoding="utf-8") != first_test


def test_a_noop_writes_no_evidence(tmp_path: Path) -> None:
    root = _tree(tmp_path / "tree", "0.99.5")
    before = (root / CONTRACT).read_bytes()
    _bump(root, "v0.99.1")

    assert (root / CONTRACT).read_bytes() == before
    assert not (root / BUMP_TEST).exists()


def test_evidence_is_refused_while_the_version_is_not_bumped(tmp_path: Path) -> None:
    root = _tree(tmp_path / "tree", "0.99.1")
    before = (root / CONTRACT).read_bytes()
    result = _write_evidence(root, "v0.99.1")

    assert not result.success
    assert (root / CONTRACT).read_bytes() == before
    assert not (root / BUMP_TEST).exists()


@pytest.mark.parametrize(("version", "exit_code"), [("0.99.2", 0), ("0.99.1", 1)])
def test_the_node_command_writes_or_fails_the_step(
    tmp_path: Path, version: str, exit_code: int
) -> None:
    root = _tree(tmp_path / "tree", version)
    request = tmp_path / "request.json"
    request.write_text(
        ModelPostReleaseDevBumpRequest(
            released_version="0.99.1", repo_root=str(root)
        ).model_dump_json(),
        encoding="utf-8",
    )
    # The job's own command line: the project installs no `onex` script.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "omnibase_core.cli.cli_commands",
            "node",
            NODE,
            "--contract",
            str(NODE_CONTRACT),
            "--input",
            str(request),
            "--backend",
            "event_bus=inmemory",
            "--state-root",
            str(tmp_path / "state"),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )

    assert result.returncode == exit_code, result.stdout + result.stderr
    assert (root / BUMP_TEST).exists() is (exit_code == 0)


def test_the_release_job_writes_and_commits_the_evidence() -> None:
    workflow = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["post-release-dev-bump"]["steps"]
    script = "\n".join(step.get("run", "") for step in steps)

    assert f"python -m omnibase_core.cli.cli_commands node {NODE} " in script
    assert script.index("runner_image_identity.py") < script.index(NODE)
    add_line = next(line for line in script.splitlines() if "git add" in line)
    assert CONTRACT in add_line.split()
    assert BUMP_TEST in add_line.split()


@pytest.mark.live_contact("tests/ci/fixtures/omn28607_bump_pr_binds_no_evidence.json")
def test_the_recorded_bump_gains_a_contract_item_and_a_test(
    recorded_response: dict[str, Any],
) -> None:
    # The release job's own commit held no contract and no test, so the
    # evidence gate had nothing of the bump's to run.
    recorded = recorded_response["bump_commit_files"]
    assert not [p for p in recorded if p.startswith(("contracts/", "tests/"))]
    workflow = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["post-release-dev-bump"]["steps"]
    script = "\n".join(step.get("run", "") for step in steps)
    add_line = next(line for line in script.splitlines() if "git add" in line)
    assert set(add_line.split()[2:]) == {*recorded, CONTRACT, BUMP_TEST}
