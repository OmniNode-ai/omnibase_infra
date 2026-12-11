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


FIXTURE = ROOT / "tests" / "ci" / "fixtures" / "ci_run_42139619077_jobs_omn22545.json"


def test_recorded_before_run_short_job_minutes() -> None:
    """The before-fold runner minutes in jobs under 2 minutes, from the recorded run.

    AC3's run-history falsifier (20 runs before, 20 after the merge) needs the
    merged history; this pins the recorded before-fold basis the PR body quotes
    and requires the two recorded jobs to be one job in the workflow, so it
    fails where the fold is absent.
    """
    import json
    from datetime import datetime

    def _secs(job: dict[str, Any]) -> int:
        def _t(key: str) -> datetime:
            return datetime.fromisoformat(job[key].replace("Z", "+00:00"))

        return int((_t("completed_at") - _t("started_at")).total_seconds())

    jobs = json.loads(FIXTURE.read_text(encoding="utf-8"))["jobs"]
    by_name = {j["name"]: _secs(j) for j in jobs}
    assert by_name["Topic Naming Lint"] == 92
    assert by_name["Topic Enum Drift Check"] == 34
    assert all(by_name[n] < 120 for n in REMOVED_JOBS.values())
    assert set(FOLDED_JOBS) <= set(_jobs())
    assert not set(REMOVED_JOBS) & set(_jobs())
    short = [s for s in by_name.values() if s < 120]
    assert len(short) == 68
    assert sum(short) == 2167
    assert sum(by_name.values()) == 12167
