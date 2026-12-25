# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""No event-triggered job in this repository publishes the redeploy command.

This repository is public, so its jobs run on hosted runners, and the publisher
refuses to publish from one. A job that runs it on a push or pull request event
therefore fails on every runtime merge (OMN-28161). ``workflow_call`` reusables
are out of scope: they run in the caller's context.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
PUBLISHER = "trigger_rebuild_on_merge.py"
EVENTS = frozenset({"push", "pull_request", "pull_request_target"})


def _publishing_jobs(document: dict[object, Any]) -> list[str]:
    # PyYAML reads the bare key ``on`` as the boolean True.
    triggers = document.get("on", document.get(True))
    names = {triggers} if isinstance(triggers, str) else set(triggers or ())
    if not names & EVENTS:
        return []
    jobs = document.get("jobs") or {}
    assert isinstance(jobs, dict)
    return [
        str(job_id)
        for job_id, job in jobs.items()
        if any(PUBLISHER in str(step.get("run", "")) for step in job.get("steps", []))
    ]


def test_no_event_triggered_job_publishes_the_redeploy_command() -> None:
    found = [
        f"{path.name}:{job}"
        for path in sorted(WORKFLOWS.glob("*.yml"))
        for job in _publishing_jobs(yaml.safe_load(path.read_text(encoding="utf-8")))
    ]
    assert found == []


def test_the_scan_sees_a_publishing_job() -> None:
    """Positive control: an empty result above is not a scan that reads nothing."""
    document = yaml.safe_load(
        "on: {pull_request: {types: [closed]}}\n"
        f"jobs: {{publish: {{steps: [{{run: uv run python scripts/{PUBLISHER}}}]}}}}\n"
    )
    assert _publishing_jobs(document) == ["publish"]
