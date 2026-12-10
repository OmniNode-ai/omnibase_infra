# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The chain canary workflows pass the public runner placement check (OMN-26940).

omnibase_infra is public, so a job may reach the lab runner pool only through the
private-caller guard; every public event resolves to the hosted fallback.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
CANARY_FILES = (
    "chain-canary.yml",
    "chain-canary-c11-negative-paths.yml",
    "chain-canary-c12-provider-catalogue.yml",
    "chain-canary-c16-receipt-identity.yml",
    "chain-canary-c28-consumer-flow.yml",
)
GUARD = "${{ github.event.repository.private && ("
HOSTED_FALLBACK = ") || fromJSON('[\"ubuntu-latest\"]') }}"


def is_private_guarded(runs_on: object) -> bool:
    """True when ``runs-on`` reaches a non-hosted route only for a private caller."""
    text = " ".join(str(runs_on).split())
    return text.startswith(GUARD) and text.endswith(HOSTED_FALLBACK)


def test_guard_detector_positive_control() -> None:
    assert not is_private_guarded("${{ fromJSON(vars.LAB_PROBE_RUNS_ON_JSON) }}")
    assert is_private_guarded(
        "${{ github.event.repository.private && ( fromJSON(vars.X) ) "
        "|| fromJSON('[\"ubuntu-latest\"]') }}"
    )


@pytest.mark.parametrize("name", CANARY_FILES)
def test_every_canary_job_takes_the_lab_route_only_for_a_private_caller(
    name: str,
) -> None:
    jobs = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))["jobs"]
    assert jobs
    for job_id, job in jobs.items():
        assert is_private_guarded(job["runs-on"]), f"{name}:{job_id}"
