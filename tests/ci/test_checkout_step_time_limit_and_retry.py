# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-28732: a hung checkout must not cost a CI job its whole time limit.

A checkout that hangs runs until the job's own limit ends it, and in the merge
queue that fails the whole entry. Every ``ci.yml`` job that checks out this
repository must cut the checkout off after a few minutes and try it once more.
A second failure still fails the job.

Two shapes do that. Most jobs carry two checkout steps: the first may fail,
the second runs only then and may not. Existing checks hold the steps of the
other jobs to a single blocking step, so theirs is retried inside the step: git
aborts a transfer that goes silent, and ``actions/checkout`` itself makes three
attempts at its fetch. None of those checks is changed.

GitHub composite actions cannot carry a step time limit, and a repository-local
action is not readable before the checkout, so the limit and retry live on the
steps of the shared CI workflow.
"""

from __future__ import annotations

import os
import socket
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW = REPO_ROOT / ".github/workflows/ci.yml"
CHECKOUT = "actions/checkout@"
# Normal checkouts finish within a minute; two attempts must still fit inside
# the 15 minute limit most jobs carry.
MAX_STEP_MINUTES = 5
# Jobs whose one checkout step is bounded and retried by the action itself.
STALL_BOUND_JOBS = (
    "canonical-file-shape",
    "ci-cascade-reason-graph",
    "ci-summary",
    "core-validators",
    "delegation-seam-gate",
    "integration-guard",
    "laptop-profile-paths",
    "lint",
    "migration-freeze",
    "onex-validation",
    "skip-count-ratchet",
    "topic-drift-check",
    "topic-gates",
    "version-pin-check",
)
MAX_BOUND_STEP_MINUTES = 10
# actions/checkout: three attempts at the fetch, at most 20 s between them.
ACTION_ATTEMPTS = 3
ACTION_MAX_PAUSE_SECONDS = 20
STALL_KEYS = ("GIT_HTTP_LOW_SPEED_LIMIT", "GIT_HTTP_LOW_SPEED_TIME")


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
        if job_id not in STALL_BOUND_JOBS
        for index, step in enumerate(job.get("steps", []))
        if _is_own_checkout(step) and not _is_retry(step)
    ]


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


def test_no_checkout_is_tried_a_third_time() -> None:
    for job_id, job in _jobs().items():
        if job_id in STALL_BOUND_JOBS:
            continue
        steps = job.get("steps", [])
        retries = [s for s in steps if _is_own_checkout(s) and _is_retry(s)]
        firsts = [s for s in steps if _is_own_checkout(s) and not _is_retry(s)]
        assert len(retries) == len(firsts), job_id


def _bound_checkouts(job_id: str) -> list[dict[str, Any]]:
    return [s for s in _jobs()[job_id]["steps"] if _is_own_checkout(s)]


@pytest.mark.parametrize("job_id", STALL_BOUND_JOBS)
def test_single_step_checkout_is_limited_and_stall_bound(job_id: str) -> None:
    checkouts = _bound_checkouts(job_id)
    assert len(checkouts) == 1
    step = checkouts[0]
    env = step.get("env", {})

    assert "continue-on-error" not in step, "a failed checkout must fail the job"
    limit_seconds = 60 * step.get("timeout-minutes", 0)
    assert 0 < limit_seconds <= 60 * MAX_BOUND_STEP_MINUTES
    assert int(env.get(STALL_KEYS[0], 0)) > 0, "a silent transfer is never cut"
    stall_seconds = int(env.get(STALL_KEYS[1], 0))
    assert stall_seconds > 0
    worst = ACTION_ATTEMPTS * stall_seconds
    worst += (ACTION_ATTEMPTS - 1) * ACTION_MAX_PAUSE_SECONDS
    assert worst <= limit_seconds, "the step limit ends the job before the retries"


def test_the_stall_bound_ends_a_silent_transfer() -> None:
    """The workflow's own variables make git give up on a server that says nothing.

    The wait is shortened from the workflow's value so the test stays quick.
    """
    env = dict(_bound_checkouts("lint")[0]["env"])
    env[STALL_KEYS[1]] = "2"
    with socket.create_server(("127.0.0.1", 0)) as server:
        url = f"http://127.0.0.1:{server.getsockname()[1]}/silent.git"
        done = subprocess.run(
            ["git", "ls-remote", url],
            env={
                **scrub_git_location_env(os.environ),
                **env,
                "NO_PROXY": "127.0.0.1",
                "no_proxy": "127.0.0.1",
            },
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    assert done.returncode != 0
    assert "Operation too slow" in done.stderr
