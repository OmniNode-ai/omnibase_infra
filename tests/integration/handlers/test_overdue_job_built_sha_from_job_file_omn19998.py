# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Job-file read through the overdue decision for a lineage-less dev job (OMN-19998).

Reads a job record from a directory of job files with the runtime reader, hands the
job it returns to the overdue handler, and checks the decision a lineage-less record
(job 32ae3c81, 2026-12-09) now gets: REQUEST, not WAIT coalesced.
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
from omnibase_infra.nodes.node_deploy_job_reading_effect import (
    runtime_deploy_job_reading as caller,
)

pytestmark = pytest.mark.integration

_BUILT = "b5c84ce973b48190e64bfc24b4b366e3df9c205d"
_MERGE = "b3d9549e2bde58ed35c1bc1d7d5223435393cd48"
_JOB = "32ae3c81-5fe2-4a82-b88d-289e587521c9"


def _decide(job_dir: Path) -> tuple[str, str]:
    for relative in caller._OVERDUE_MODULES:
        caller._load(relative)
    jobs = caller._overdue_jobs(job_dir)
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
                "jobs": list(jobs),
                "descendant_shas": [],
            }
        )
    )
    return decision.outcome, decision.reason


def test_job_file_without_lineage_requests_the_overdue_build(tmp_path: Path) -> None:
    record = {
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
    (tmp_path / f"{_JOB}.json").write_text(json.dumps(record), encoding="utf-8")
    assert _decide(tmp_path) == ("REQUEST", "overdue_no_build")
