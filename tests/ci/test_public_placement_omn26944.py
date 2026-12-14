# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The provider rung, front door, bastion and baselines workflows pass the public placement check (OMN-26944).

omnibase_infra is public, so a job may reach a lab runner only through the
private-caller guard; every public event resolves to the hosted fallback.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
FILES = (
    "provider-rung-canary.yml",
    "r1-front-door-probe.yml",
    "msk-bastion-canary.yml",
    "baselines-scheduler.yml",
)
GUARD = "${{ github.event.repository.private && ("
HOSTED_FALLBACK = ") || fromJSON('[\"ubuntu-latest\"]') }}"


def is_private_guarded(runs_on: object) -> bool:
    text = " ".join(str(runs_on).split())
    return text.startswith(GUARD) and text.endswith(HOSTED_FALLBACK)


def test_guard_detector_positive_control() -> None:
    assert not is_private_guarded("${{ fromJSON(vars.LAB_PROBE_RUNS_ON_JSON) }}")
    assert not is_private_guarded(["self-hosted", "omnibase-verify"])
    assert is_private_guarded(
        "${{ github.event.repository.private && ( fromJSON(vars.X) ) "
        "|| fromJSON('[\"ubuntu-latest\"]') }}"
    )


@pytest.mark.parametrize("name", FILES)
def test_every_job_takes_the_lab_route_only_for_a_private_caller(name: str) -> None:
    jobs = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))["jobs"]
    assert jobs
    for job_id, job in jobs.items():
        assert is_private_guarded(job["runs-on"]), f"{name}:{job_id}"
