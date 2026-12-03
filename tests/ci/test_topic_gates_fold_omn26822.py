# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The folded topic gate job: every step guarded, declared names in step (OMN-26822)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
REQUIRED_CHECKS = ROOT / ".github" / "required-checks.yaml"
SUMMARY_GATE = ROOT / "scripts" / "ci" / "ci_summary_gate.py"
ROUTING_POLICY = ROOT / "config" / "runner_routing_policy.yaml"
VALIDATOR_REQUIREMENTS = (
    ROOT / "architecture-handshakes" / "validator-requirements.yaml"
)

GUARD = "${{ !cancelled() }}"
FOLDED_JOBS = {"topic-gates": "Topic Gates"}
REMOVED_JOBS = {
    "topic-enum-drift": "Topic Enum Drift Check",
    "topic-naming-lint": "Topic Naming Lint",
}


def _jobs() -> dict[str, Any]:
    jobs = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    assert isinstance(jobs, dict)
    return jobs


@pytest.mark.unit
@pytest.mark.parametrize("job_id", FOLDED_JOBS)
def test_every_step_of_a_folded_job_is_guarded(job_id: str) -> None:
    unguarded = [
        step.get("name", step.get("uses", "<unnamed>"))
        for step in _jobs()[job_id]["steps"]
        if step.get("if") != GUARD
    ]
    assert not unguarded, f"{job_id} steps lack `if: {GUARD}`: {unguarded}"


@pytest.mark.unit
def test_guard_check_refuses_a_step_without_it() -> None:
    steps = [{"name": "guarded", "if": GUARD}, {"name": "bare", "run": "true"}]
    assert [s["name"] for s in steps if s.get("if") != GUARD] == ["bare"]


@pytest.mark.unit
@pytest.mark.parametrize(("job_id", "display"), FOLDED_JOBS.items())
def test_folded_job_is_declared_everywhere_it_is_named(
    job_id: str, display: str
) -> None:
    assert _jobs()[job_id]["name"] == display
    manifest = yaml.safe_load(REQUIRED_CHECKS.read_text(encoding="utf-8"))
    rows = [g for g in manifest["gates"] if g["name"] == display]
    assert len(rows) == 1
    assert rows[0]["job_path"] == [job_id]
    assert rows[0]["mode"] == "REQUIRED"
    assert f'"{display}"' in SUMMARY_GATE.read_text(encoding="utf-8")
    routing = ROUTING_POLICY.read_text(encoding="utf-8")
    assert f"        - {display}\n" in routing


@pytest.mark.unit
@pytest.mark.parametrize(("job_id", "display"), REMOVED_JOBS.items())
def test_removed_job_name_is_named_nowhere_declared(job_id: str, display: str) -> None:
    assert job_id not in _jobs()
    for job in _jobs().values():
        assert job_id not in (job.get("needs") or [])
    manifest = yaml.safe_load(REQUIRED_CHECKS.read_text(encoding="utf-8"))
    assert display not in {g["name"] for g in manifest["gates"]}
    for path in (SUMMARY_GATE, ROUTING_POLICY, VALIDATOR_REQUIREMENTS):
        assert display not in path.read_text(encoding="utf-8"), path.name
