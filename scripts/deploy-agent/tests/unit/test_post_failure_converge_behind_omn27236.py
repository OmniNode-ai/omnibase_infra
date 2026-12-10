# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27236 AC1: the post-failure converge reports behind when dev runs an older revision.

Dev job 04bbd833 built origin/dev 2427bf912, failed, and the boot guard rolled the lane
back to 95d8b3694. The head is the failed job's source, so the rule refused with
``up_to_date`` although the lane runs an ancestor of the head. The verdict names the lag:
``behind``. It still starts no rebuild (the head would fail the same way).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from deploy_agent.executor import load_dev_boot_guard
from deploy_agent.job_state import JobState, JobStore

pytestmark = pytest.mark.unit

reading = load_dev_boot_guard(
    "nodes.node_deploy_job_reading_effect.runtime_deploy_job_reading"
)
rule = sys.modules[
    type(reading.post_failure_converge(object(), lambda: None)).__module__
]
EnumPostFailureVerdict = rule.EnumPostFailureVerdict

HEAD = "2427bf9123cc267eec7654f2a8e5d5b8fcc1e61f"
RUNNING = "95d8b3694" + "0" * 31
NOW = datetime(2026, 12, 10, 18, 30, tzinfo=UTC)
FIXTURE = Path(__file__).parent / "fixtures" / "recorded_job_ca1533c4_omn26429.json"


def _inputs(**overrides: Any) -> Any:
    values: dict[str, Any] = {
        "now": NOW,
        "job_active": False,
        "failed_job": rule.ModelFailedDevJob(
            correlation_id=uuid4(),
            requested_by="gha/omnibase_infra/dev",
            sources={"omnibase_infra": HEAD},
        ),
        "heads": {"omnibase_infra": HEAD},
        "probe_blocker": None,
        "windows_error": None,
        "attempted": frozenset(),
    }
    values.update(overrides)
    return rule.ModelPostFailureInputs(**values)


def test_running_an_ancestor_of_the_head_reports_behind() -> None:
    decision = rule.decide(_inputs(running_behind=frozenset({"omnibase_infra"})))
    assert decision.verdict is EnumPostFailureVerdict.BEHIND
    assert HEAD[:12] in decision.detail
    assert decision.heads == {}
    assert decision.attempt_keys == ()


def test_running_the_head_still_reports_up_to_date() -> None:
    decision = rule.decide(_inputs())
    assert decision.verdict is EnumPostFailureVerdict.UP_TO_DATE


def _host(tmp_path: Path, running: str | None, ancestor: bool) -> Any:
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    recorded = JobState.model_validate(json.loads(FIXTURE.read_text())["job"])
    (jobs / f"{recorded.correlation_id}.json").write_text(recorded.model_dump_json())
    source = rule.failed_dev_job(rule.latest_terminal_dev_job(jobs)).sources[
        "omnibase_infra"
    ]
    return SimpleNamespace(
        job_store=JobStore(jobs),
        _router=object(),
        _allowed_lanes=("dev",),
        _idle_converge_now=lambda: NOW,
        _idle_read_head_ref=lambda repo: source,
        _idle_read_running_ref=lambda repo: running,
        _idle_running_contains=lambda repo, older, newer: ancestor,
        _idle_probe_blocker=lambda now: None,
        _lane_flags=rule.NoFlags(),
    )


def test_the_agent_reads_the_running_revision_and_reports_behind(
    tmp_path: Path,
) -> None:
    host = _host(tmp_path, RUNNING, ancestor=True)
    decision = rule.PostFailureConverge(host, lambda: None).check()
    assert decision is not None
    assert decision.verdict is EnumPostFailureVerdict.BEHIND


@pytest.mark.parametrize("running", [None, RUNNING])
def test_an_unreadable_or_unrelated_running_revision_stays_up_to_date(
    tmp_path: Path, running: str | None
) -> None:
    host = _host(tmp_path, running, ancestor=False)
    decision = rule.PostFailureConverge(host, lambda: None).check()
    assert decision is not None
    assert decision.verdict is EnumPostFailureVerdict.UP_TO_DATE
