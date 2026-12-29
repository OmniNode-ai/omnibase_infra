# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-28732: a hung checkout must not cost a CI job its whole time limit.

A checkout that hangs runs until the job's own limit ends it, and in the merge
queue that fails the whole entry. Every ``ci.yml`` job that checks out this
repository must cut the checkout off after a few minutes and try it once more.
The two limits together stay under the job's limit, so the second try can run.
A second failure still fails the job.

Some jobs keep a single try for now: an existing test or commit hook on each of
them refuses a ``continue-on-error`` step, a second checkout step or a step
that reads a step outcome. They are listed below with that check, and none of
those checks is changed.

GitHub composite actions cannot carry a step time limit, and a repository-local
action is not readable before the checkout, so the limit and retry live on the
steps of the shared CI workflow.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW = REPO_ROOT / ".github/workflows/ci.yml"
CHECKOUT = "actions/checkout@"
# Normal checkouts finish within a minute; two attempts must still fit inside
# the job's own limit, which is checked per job below.
MAX_STEP_MINUTES = 5
# job -> the existing test or hook script that holds its steps. Shrink only.
ONE_TRY_JOBS = {
    "canonical-file-shape": "test_core_validators_wired_omn21538.py",
    "ci-cascade-reason-graph": "test_ci_summary_gate.py",
    "ci-summary": "test_ci_summary_gate.py",
    "core-validators": "test_core_validators_wired_omn21538.py",
    "delegation-seam-gate": "test_ci_summary_gate.py",
    "integration-guard": "test_integration_guard_pull_fatality.py",
    "laptop-profile-paths": "test_runtime_boot_dev_lane_class_omn17427.py",
    "lint": "test_staged_precommit_backstops_omn19612.py",
    "migration-freeze": "test_ci_workflow_resilience.py",
    "onex-validation": "test_staged_precommit_backstops_omn19612.py",
    "skip-count-ratchet": "test_skip_count_ratchet_omn18776.py",
    "topic-drift-check": "reject-required-check-skip-vector hook",
    "topic-gates": "test_topic_gates_fold_omn26822.py",
    "version-pin-check": "test_version_pin_check_noop_dropped_omn20922.py",
}


def _jobs() -> dict[str, dict[str, Any]]:
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    jobs: dict[str, dict[str, Any]] = workflow["jobs"]
    return jobs


def _is_own_checkout(step: dict[str, Any]) -> bool:
    return str(step.get("uses", "")).startswith(CHECKOUT) and (
        "repository" not in (step.get("with") or {})
    )


def _is_retry(step: dict[str, Any]) -> bool:
    return ".outcome == 'failure'" in str(step.get("if", ""))


def _first_tries() -> list[tuple[str, int]]:
    return [
        (job_id, index)
        for job_id, job in _jobs().items()
        if job_id not in ONE_TRY_JOBS
        for index, step in enumerate(job.get("steps", []))
        if _is_own_checkout(step) and not _is_retry(step)
    ]


def _fits(first_minutes: int, second_minutes: int, job_minutes: int) -> bool:
    return first_minutes + second_minutes < job_minutes


def test_limits_that_add_up_to_the_job_limit_do_not_fit() -> None:
    """Control: no job sits on this boundary, so it is pinned here."""
    assert _fits(4, 5, 10)
    assert not _fits(5, 5, 10)


def test_the_workflow_has_checkouts_to_judge() -> None:
    """Positive control: an empty list would make the cases below pass unread."""
    first_tries = _first_tries()
    assert len(first_tries) >= 40
    assert "lockfile-cve-scan" in {job_id for job_id, _ in first_tries}


@pytest.mark.parametrize(
    ("job_id", "index"),
    _first_tries(),
    ids=[f"{job_id}-{index}" for job_id, index in _first_tries()],
)
def test_checkout_is_limited_and_tried_once_more(job_id: str, index: int) -> None:
    steps = _jobs()[job_id]["steps"]
    first = steps[index]

    assert 0 < first.get("timeout-minutes", 0) <= MAX_STEP_MINUTES, (
        "a hung checkout runs until the job limit"
    )
    assert first.get("continue-on-error") is True, "no second try after a failure"

    second = steps[index + 1]
    failed = f"steps.{first['id']}.outcome == 'failure'"
    assert failed in second.get("if", ""), "the next step is not the second try"
    assert second["uses"] == first["uses"]
    assert second.get("with") == first.get("with"), "the retry must check out the same"
    assert second.get("env") == first.get("env")
    assert 0 < second.get("timeout-minutes", 0) <= MAX_STEP_MINUTES
    assert "continue-on-error" not in second, (
        "a second failed checkout must still fail the job"
    )


@pytest.mark.parametrize(
    ("job_id", "index"),
    _first_tries(),
    ids=[f"{job_id}-{index}" for job_id, index in _first_tries()],
)
def test_both_tries_fit_under_the_job_limit(job_id: str, index: int) -> None:
    """A job ended by its own limit never gets to the second try."""
    job = _jobs()[job_id]
    first, second = job["steps"][index : index + 2]

    assert _fits(
        first["timeout-minutes"], second["timeout-minutes"], job["timeout-minutes"]
    ), (
        f"checkout limits {first['timeout-minutes']} + {second['timeout-minutes']} "
        f"minutes reach the job limit of {job['timeout-minutes']}"
    )


def test_no_checkout_is_tried_a_third_time() -> None:
    for job_id, job in _jobs().items():
        if job_id in ONE_TRY_JOBS:
            continue
        steps = job.get("steps", [])
        retries = [s for s in steps if _is_own_checkout(s) and _is_retry(s)]
        firsts = [s for s in steps if _is_own_checkout(s) and not _is_retry(s)]
        assert len(retries) == len(firsts), job_id


@pytest.mark.parametrize("job_id", sorted(ONE_TRY_JOBS))
def test_a_job_listed_as_one_try_still_is_one(job_id: str) -> None:
    """A job that gains the retry must leave the list in the same change."""
    checkouts = [s for s in _jobs()[job_id]["steps"] if _is_own_checkout(s)]
    assert checkouts
    assert not any(_is_retry(s) or "continue-on-error" in s for s in checkouts)
    check = ONE_TRY_JOBS[job_id]
    if check.endswith(".py"):
        assert (REPO_ROOT / "tests/ci" / check).is_file()
