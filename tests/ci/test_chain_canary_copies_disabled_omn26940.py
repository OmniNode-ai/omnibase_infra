# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The five chain canary copies here never run (OMN-26940).

The workflows moved to the private repository, where the same probes run on
the lab pool. The files stay so the probe scripts, tests and pins that read them
keep their text, but every job is switched off.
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


def disabled(job: dict[str, object]) -> bool:
    return str(job.get("if", "")).replace(" ", "") == "${{false}}"


def test_detector_positive_control() -> None:
    assert disabled({"if": "${{ false }}"})
    assert not disabled({"runs-on": "x"})
    assert not disabled({"if": "${{ github.event_name == 'schedule' }}"})


@pytest.mark.parametrize("name", CANARY_FILES)
def test_every_job_of_the_old_copy_is_switched_off(name: str) -> None:
    jobs = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))["jobs"]
    assert jobs
    for job_id, job in jobs.items():
        assert disabled(job), f"{name}:{job_id} still runs"
