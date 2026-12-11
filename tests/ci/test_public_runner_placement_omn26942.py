# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-26942: the runner route, parity and arm64 proof workflows pass the public runner placement check."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
FILES = (
    "runner-route-probe.yml",
    "runner-route-reusable.yml",
    "shared-env-runner-parity.yml",
    "arm64-verify-runner-proof.yml",
)


def _runs_on(name: str) -> dict[str, object]:
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    return {
        job: spec["runs-on"] for job, spec in data["jobs"].items() if "runs-on" in spec
    }


@pytest.mark.parametrize("name", FILES)
def test_every_job_selects_the_literal_hosted_label(name: str) -> None:
    placements = _runs_on(name)
    assert placements
    assert {job: v for job, v in placements.items() if v != "ubuntu-latest"} == {}


def test_the_self_hosted_and_arm64_lab_jobs_are_gone() -> None:
    parity = yaml.safe_load(
        (WORKFLOWS / "shared-env-runner-parity.yml").read_text(encoding="utf-8")
    )
    arm64 = yaml.safe_load(
        (WORKFLOWS / "arm64-verify-runner-proof.yml").read_text(encoding="utf-8")
    )
    assert "self-hosted-fleet" not in parity["jobs"]
    assert "arm64-verify-proof" not in arm64["jobs"]


def test_the_positive_control_sees_a_non_hosted_label() -> None:
    doc = yaml.safe_load("jobs:\n  j:\n    runs-on: [self-hosted, x]\n")
    assert doc["jobs"]["j"]["runs-on"] != "ubuntu-latest"


@pytest.mark.live_contact("tests/ci/fixtures/omn26942_placement_recording.json")
def test_recorded_validator_errors_no_longer_name_a_live_job(
    recorded_response: dict[str, object],
) -> None:
    errors = recorded_response["error_lines"]
    assert isinstance(errors, list)
    assert len(errors) == 5
    for line in errors:
        location = str(line).split(": ", 2)[1]
        name, job = location.split(":jobs.")
        data = yaml.safe_load((WORKFLOWS / Path(name).name).read_text(encoding="utf-8"))
        spec = data["jobs"].get(job)
        assert spec is None or spec["runs-on"] == "ubuntu-latest", line
