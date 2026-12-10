# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A dev job with no lineage record still names the sha it built (OMN-19998).

THE RECORD
----------
2026-12-09 on h201: job 32ae3c81 (``agent/idle-converge-released``, ``origin/dev``) was
accepted at 04:48:48Z and built b5c84ce, a head older than the merges omnibase_infra#6601
(04:30:19Z) and #6602 (04:35:08Z). Its record has ``lineage: null`` and ``git_sha:
b5c84ce...``. The runtime reader took the built sha from the lineage alone, so the sha read as
unread, the decision doubted it, and every merge it could not be told apart from waited as
``coalesced`` for the full hour: the requests for #6601 (due 05:30:19Z) and #6602 (due
05:35:08Z) went out at 05:49:08Z, when the job's coalesce hour ended.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_dev_merge_build_overdue import (
    HandlerDevMergeBuildOverdue,
)
from omnibase_infra.models.model_overdue_dev_merge_build_request import (
    ModelOverdueDevMergeBuildRequest,
)
from omnibase_infra.models.model_overdue_dev_merge_job import ModelOverdueDevMergeJob
from omnibase_infra.nodes.node_deploy_job_reading_effect import (
    runtime_deploy_job_reading as caller,
)

pytestmark = pytest.mark.unit

_BUILT = "b5c84ce973b48190e64bfc24b4b366e3df9c205d"
_MERGE = "b3d9549e2bde58ed35c1bc1d7d5223435393cd48"
_JOB = "32ae3c81-5fe2-4a82-b88d-289e587521c9"


def _record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "correlation_id": _JOB,
        "accepted_at": "2026-12-09T04:48:48.712111Z",
        "status": "success",
        "git_sha": _BUILT,
        "lineage": None,
        "command": {
            "runtime_lane": "dev",
            "git_ref": "origin/dev",
            "requested_by": "agent/idle-converge-released",
        },
    }
    record.update(overrides)
    return record


def _read(tmp_path: Path, record: dict[str, object]) -> ModelOverdueDevMergeJob:
    for relative in caller._OVERDUE_MODULES:
        caller._load(relative)
    (tmp_path / f"{_JOB}.json").write_text(json.dumps(record), encoding="utf-8")
    (job,) = caller._overdue_jobs(tmp_path)
    assert isinstance(job, ModelOverdueDevMergeJob)
    return job


def _decide(
    job: ModelOverdueDevMergeJob, descendants: tuple[str, ...]
) -> tuple[str, str]:
    decision = HandlerDevMergeBuildOverdue().handle(
        ModelOverdueDevMergeBuildRequest.model_validate(
            {
                "repository": "omnibase_infra",
                "merge_sha": _MERGE,
                "merged_at": datetime(2026, 12, 9, 4, 35, 8, tzinfo=UTC),
                "runtime_class": "RUNTIME",
                "now": datetime(2026, 12, 9, 5, 39, 0, tzinfo=UTC),
                "window_seconds": 3600,
                "coalesce_seconds": 3600,
                "jobs": [job],
                "descendant_shas": list(descendants),
            }
        )
    )
    return decision.outcome, decision.reason


def test_a_job_without_lineage_names_the_sha_its_record_built(tmp_path: Path) -> None:
    assert _read(tmp_path, _record()).built_sha == _BUILT


def test_a_build_of_an_older_head_does_not_coalesce_a_merge_it_lacks(
    tmp_path: Path,
) -> None:
    job = _read(tmp_path, _record())
    assert _decide(job, ()) == ("REQUEST", "overdue_no_build")


def test_a_lineage_ref_still_wins_over_the_record_sha(tmp_path: Path) -> None:
    other = "c" * 40
    lineage = {"resolved_ref": other, "build_ref": other}
    assert _read(tmp_path, _record(lineage=lineage)).built_sha == other


def test_a_job_whose_record_names_no_sha_stays_unread_and_coalesces(
    tmp_path: Path,
) -> None:
    job = _read(tmp_path, _record(git_sha=""))
    assert job.built_sha == ""
    assert _decide(job, ()) == ("WAIT", "coalesced")


def test_a_sha_that_is_not_a_full_sha_is_not_read(tmp_path: Path) -> None:
    assert _read(tmp_path, _record(git_sha=_BUILT[:12])).built_sha == ""
