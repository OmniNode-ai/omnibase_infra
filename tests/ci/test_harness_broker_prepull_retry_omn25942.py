# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The harness broker pre-pull steps retry a registry flake (OMN-25942).

Bus ACL Boundary job 143405397130 on omnibase_infra#6440 failed at its
``docker pull`` of the digest-pinned broker image with ``TLS handshake
timeout`` from auth.docker.io. A single bare pull turns a registry blip into a
red required check. Every pre-pull step must retry a bounded number of times
and still fail closed when the pull never succeeds.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

CI_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
STEP_NAME = "Pre-pull the harness broker image"
REDPANDA = "docker.redpanda.com/redpandadata/redpanda"


def _prepull_steps() -> list[tuple[str, str]]:
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    found: list[tuple[str, str]] = []
    for job_id, job in workflow["jobs"].items():
        for step in job.get("steps", []):
            if step.get("name") == STEP_NAME:
                found.append((job_id, step["run"]))
    return found


def test_prepull_steps_exist() -> None:
    assert len(_prepull_steps()) >= 2


@pytest.mark.parametrize(("job_id", "script"), _prepull_steps())
def test_prepull_retries_and_fails_closed(job_id: str, script: str) -> None:
    assert REDPANDA in script, job_id
    assert "for attempt in" in script, (
        f"{job_id}: the broker image pull is a single bare docker pull; "
        "a registry TLS timeout turns the required check red"
    )
    assert "exit 1" in script, f"{job_id}: retries must still fail closed"
