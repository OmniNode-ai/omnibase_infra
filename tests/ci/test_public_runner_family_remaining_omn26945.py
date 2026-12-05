# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-26945: the remaining flagged jobs of this public repository run on a hosted runner.

CI runners are for private repositories only (RULING 2026-10-16T07:07:09Z). Each job named
here reads GitHub, a registry or the checked-out tree and reaches no lab service, so it
selects the literal GitHub-hosted label. The fleet-targeted runner-playwright-canary
workflow cannot run on a hosted runner and is removed.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
HOSTED_RUNNER = "ubuntu-latest"
JOBS = (
    ("delegation-health-reusable.yml", "delegation-health"),
    ("deliver-dev-candidate-to-staging.yml", "dispatch-to-staging"),
    ("dev-baseline-publisher.yml", "publish-baseline"),
    ("docker-build.yml", "docker-build"),
    ("docker-build.yml", "docker-integration-tests"),
    ("evidence-autoclose-sweep.yml", "evidence-autoclose-sweep"),
    ("hostile-reviewer.yml", "hostile-review"),
    ("lab-proof-receipt.yml", "post"),
    ("nightly-integration.yml", "guard-live-host"),
    ("nightly-integration.yml", "integration-tests"),
    ("reusable-runtime-boot.yml", "boot"),
    ("reusable-runtime-boot.yml", "boot-catalog-local"),
    ("runner-disk-preflight.yml", "runner-disk-preflight"),
    ("runner-image-build-smoke.yml", "runner-image-build-smoke"),
)


@pytest.mark.parametrize(("name", "job"), JOBS)
def test_job_selects_the_hosted_label(name: str, job: str) -> None:
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    assert data["jobs"][job]["runs-on"] == HOSTED_RUNNER


def test_fleet_targeted_canary_workflow_is_removed() -> None:
    assert not (WORKFLOWS / "runner-playwright-canary.yml").exists()
