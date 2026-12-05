# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-26943: the lab-reaching jobs of the runtime rebuild, release train and onex-api delivery workflows.

CI runners are for private repositories only (RULING 2026-10-16T07:07:09Z). Each job
here either reaches no lab service and selects the literal hosted label, or keeps its
lab route only behind the private-repository guard, so the route a public repository
can take is hosted. The guard shape is the one the public runner placement check
proves hosted.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
HOSTED = "ubuntu-latest"
GUARD = re.compile(
    r"^\$\{\{\s*github\.event\.repository\.private\s*&&\s*\(.*\)"
    r"\s*\|\|\s*fromJSON\('\[\"ubuntu-latest\"\]'\)\s*\}\}$",
    re.DOTALL,
)
HOSTED_JOBS = (("runtime-rebuild-trigger.yml", "reemit-queued-receipts"),)
GUARDED_JOBS = (
    ("onex-api-lab-delivery-reusable.yml", "trigger-delivery"),
    ("onex-api-lab-delivery-reusable.yml", "verify-onex-api-delivered"),
    ("release-train-lab.yml", "cut-tag"),
    ("release-train-lab.yml", "deploy"),
    ("runtime-rebuild-trigger-reusable.yml", "trigger-rebuild"),
    ("runtime-rebuild-trigger-reusable.yml", "verify-sibling-converged"),
    ("runtime-rebuild-trigger.yml", "trigger-rebuild"),
    ("runtime-rebuild-trigger.yml", "verify-lane-converged"),
)


def _runs_on(workflow: str, job: str) -> object:
    document = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
    return document["jobs"][job]["runs-on"]


@pytest.mark.parametrize(("workflow", "job"), HOSTED_JOBS)
def test_lab_free_job_selects_the_hosted_label(workflow: str, job: str) -> None:
    assert _runs_on(workflow, job) == HOSTED


@pytest.mark.parametrize(("workflow", "job"), GUARDED_JOBS)
def test_lab_job_takes_its_route_only_for_a_private_repository(
    workflow: str, job: str
) -> None:
    runs_on = _runs_on(workflow, job)
    assert isinstance(runs_on, str)
    assert GUARD.match(runs_on.strip()), runs_on


def test_guard_pattern_refuses_an_unguarded_lab_route() -> None:
    """Negative control: a bare self-hosted route does not match the guard."""
    assert GUARD.match("${{ fromJSON(vars.X || '[\"self-hosted\"]') }}") is None
    assert (
        GUARD.match(
            "${{ github.event.repository.private && (fromJSON('[\"self-hosted\"]')) "
            "|| fromJSON('[\"self-hosted\"]') }}"
        )
        is None
    )
