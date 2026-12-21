# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28119: the probe prints a changed node's contract-declared lab_proof_surface so the judge can read it.

The judge (omnimarket ``node_lab_proof_judge_compute``) validates the block and holds the rule; these tests hold that the
host carries exactly the block a contract declares, prints nothing for a node that declares none, and that
node_board_probe_effect declares one.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.unit.scripts.test_prepr_pool_pr_head_receipt_omn19566 import (
    PROVE_SH,
    _git,
    _shell_function,
    scrub_git_location_env,
)

pytestmark = [pytest.mark.unit]

RUNS_BY = {"command", "schedule", "host_unit", "workflow"}
DECLARED = """\
name: {name}
event_bus:
  subscribe_topics: []
  publish_topics:
    - onex.evt.x.done.v1
lab_proof_surface:
  runs_by: command
  reason: Runs from its own command.
  substitute_proof:
    how: Its tests at the head on a lab host.
    host_classes: [lab]
"""
UNDECLARED = """\
name: {name}
event_bus:
  subscribe_topics: []
  publish_topics:
    - onex.evt.x.done.v1
"""


def _script(function: str) -> str:
    script = PROVE_SH.read_text(encoding="utf-8")
    start = script.index("IFS= read -r -d '' NODE_CONTRACT_PY")
    reader = script[start : script.index("\nPY\n", start) + 4]
    return reader + "".join(
        _shell_function(f) for f in ("changed_nodes", "node_contract_facts", function)
    )


def _repo(tmp_path: Path, contracts: dict[str, str]) -> Path:
    root = tmp_path / "root"
    nodes = root / "omnibase_infra" / "src" / "omnibase_infra" / "nodes"
    nodes.mkdir(parents=True)
    for node in contracts:
        (nodes / node).mkdir()
        (nodes / node / "contract.yaml").write_text("name: placeholder\n", "utf-8")
    repo = root / "omnibase_infra"
    _git(repo, "init", "-q", "-b", "dev")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    _git(repo, "update-ref", "refs/remotes/origin/dev", "HEAD")
    _git(repo, "switch", "-q", "-c", "pr")
    for node, contract in contracts.items():
        (nodes / node / "contract.yaml").write_text(contract.format(name=node), "utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "head")
    return root


def _declared(root: Path) -> str:
    return subprocess.run(
        [
            "bash",
            "-c",
            f'R="{root}"\n{_script("derive_live_declared")}derive_live_declared omnibase_infra',
        ],
        env=scrub_git_location_env(),
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def test_the_host_carries_the_block_a_contract_declares(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"node_a_effect": DECLARED})
    (line,) = _declared(root).splitlines()
    node, block = line.split(" ", 1)
    assert node == "node_a_effect"
    assert json.loads(block) == {
        "runs_by": "command",
        "reason": "Runs from its own command.",
        "substitute_proof": {
            "how": "Its tests at the head on a lab host.",
            "host_classes": ["lab"],
        },
    }


def test_a_node_that_declares_none_prints_nothing(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"node_a_effect": UNDECLARED})
    assert _declared(root) == ""


def test_an_unreadable_contract_prints_nothing_and_never_fails(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"node_a_effect": "name: [unclosed\n"})
    assert _declared(root) == ""


def test_the_probe_prints_the_declared_lines_beside_the_live_grep_lines() -> None:
    script = PROVE_SH.read_text(encoding="utf-8")
    assert "derive_live_declared $SUBJECTS" in script
    assert 'echo "live-grep declared: $line"' in script


def test_node_board_probe_effect_declares_where_it_runs_and_what_proves_it() -> None:
    contract = (
        Path(__file__).resolve().parents[3]
        / "src/omnibase_infra/nodes/node_board_probe_effect/contract.yaml"
    )
    doc: dict[str, Any] = yaml.safe_load(contract.read_text(encoding="utf-8"))
    block = doc["lab_proof_surface"]
    assert set(block) == {"runs_by", "reason", "substitute_proof"}
    assert block["runs_by"] in RUNS_BY
    assert block["reason"].strip()
    assert block["substitute_proof"]["how"].strip()
    assert block["substitute_proof"]["host_classes"] == ["lab"]
    assert not doc["event_bus"]["subscribe_topics"]
