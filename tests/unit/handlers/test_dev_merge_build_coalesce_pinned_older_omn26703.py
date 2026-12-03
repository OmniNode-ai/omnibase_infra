# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A build pinned to an older sha does not coalesce a later merge's request (OMN-26703).

THE RECORD
----------
The dev deploy agent on the dev lab host logged, in its own journal (agent time is EST)::

    00:58:27 overdue dev merge builds merges=81 satisfied=78 waiting=3 requests=0
    01:03:31 overdue dev merge builds merges=81 satisfied=78 waiting=3 requests=0
    01:04:08 idle converge: running bcf4c609 ... omnibase_infra 39805f8a6ecd -> dev head
             f63e12f35be8; overdue: behind 2759s of a 1200s bound

Merge ``f63e12f35`` (omnibase_infra#6483) landed 04:44:38Z, so it was due at 05:44:38Z. The
reader's own build for the earlier merges (job accepted 05:05:11Z, requested by
``agent/overdue-dev-merge-build``) was pinned to ``39805f8a6``, a commit older than
``f63e12f35``, so it never carried it. The coalesce rule still read that job as the hourly
build and answered ``WAIT coalesced`` on every tick until 06:05:11Z, 80 minutes after merge.
"""

from __future__ import annotations

import pytest

from omnibase_infra.handlers.handler_dev_merge_build_overdue import (
    HandlerDevMergeBuildOverdue,
)
from omnibase_infra.models.model_overdue_dev_merge_build_decision import (
    ModelOverdueDevMergeBuildDecision,
)
from omnibase_infra.models.model_overdue_dev_merge_build_request import (
    ModelOverdueDevMergeBuildRequest,
)

pytestmark = pytest.mark.unit

_MERGE = "f63e12f35be85c951cc5a5d22463d4e0bd8c909a"
_OLDER = "39805f8a6ecd13c4154e9aa15e8b6ec2403410d1"
_NEWER = "987546ea011cf699a9fe41869b138bfe439c7247"
_MERGED_AT = "2026-12-02T04:44:38Z"
#: The dev jobs on the host's record from 05:05Z to 06:04Z, as the agent read them.
_JOBS = [
    {
        "job_id": "fb1f1ef0-177e-564a-9a69-0d5c23beef5a",
        "runtime_lane": "dev",
        "accepted_at": "2026-12-02T05:05:11Z",
        "status": "success",
        "git_ref": _OLDER,
        "requested_by": "agent/overdue-dev-merge-build",
        "built_sha": _OLDER,
    },
    {
        "job_id": "a1af4bd4-e7b6-58a8-b0ed-ee3e50f9bb33",
        "runtime_lane": "dev",
        "accepted_at": "2026-12-02T05:28:50Z",
        "status": "superseded",
        "git_ref": _OLDER,
        "requested_by": "agent/overdue-dev-merge-build",
        "built_sha": "",
    },
]


def _decide(
    now: str, jobs: list[dict[str, str]], descendants: list[str]
) -> ModelOverdueDevMergeBuildDecision:
    return HandlerDevMergeBuildOverdue().handle(
        ModelOverdueDevMergeBuildRequest.model_validate(
            {
                "repository": "omnibase_infra",
                "merge_sha": _MERGE,
                "merged_at": _MERGED_AT,
                "runtime_class": "RUNTIME",
                "now": now,
                "window_seconds": 3600,
                "coalesce_seconds": 3600,
                "jobs": jobs,
                "descendant_shas": descendants,
            }
        )
    )


@pytest.mark.parametrize("now", ["2026-12-02T05:58:27Z", "2026-12-02T06:03:31Z"])
def test_a_build_pinned_before_the_merge_does_not_hold_the_request(now: str) -> None:
    decision = _decide(now, _JOBS, [_MERGE, _NEWER])
    assert (decision.outcome, decision.reason) == ("REQUEST", "overdue_no_build")


def test_a_build_pinned_to_a_descendant_still_carries_the_merge() -> None:
    carrying = {**_JOBS[0], "git_ref": _NEWER, "built_sha": _NEWER}
    decision = _decide("2026-12-02T05:58:27Z", [carrying], [_MERGE, _NEWER])
    assert (decision.outcome, decision.reason) == ("SATISFIED", "built_by_job")


def test_a_build_on_the_dev_head_of_unread_lineage_still_coalesces() -> None:
    hourly = {
        **_JOBS[0],
        "git_ref": "origin/dev",
        "requested_by": "agent/idle-converge",
        "built_sha": "",
    }
    decision = _decide("2026-12-02T05:58:27Z", [hourly], [_MERGE, _NEWER])
    assert (decision.outcome, decision.reason) == ("WAIT", "coalesced")


def test_a_dev_head_build_that_read_an_older_sha_does_not_hold_the_request() -> None:
    stale = {
        **_JOBS[0],
        "git_ref": "origin/dev",
        "requested_by": "agent/idle-converge",
        "built_sha": _OLDER,
    }
    decision = _decide("2026-12-02T05:58:27Z", [stale], [_MERGE, _NEWER])
    assert (decision.outcome, decision.reason) == ("REQUEST", "overdue_no_build")
