# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""node_queued_request_priority_compute folds a command the starting build carries (OMN-26369)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from omnibase_infra.handlers.queued_request_priority.handler_queued_tail_fold import (
    HandlerQueuedTailFold,
)
from omnibase_infra.models.model_queued_request_entry import ModelQueuedRequestEntry
from omnibase_infra.models.model_queued_tail_fold_request import (
    ModelQueuedTailFoldRequest,
)

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 8, 6, 0, tzinfo=UTC)


def _entry(requested_by: str, sha: str, **kw: object) -> ModelQueuedRequestEntry:
    fields: dict[str, object] = {
        "correlation_id": uuid4(),
        "runtime_lane": "dev",
        "requested_by": requested_by,
        "git_ref": sha,
        "scope": "full",
        "build_source": "workspace",
    }
    fields.update(kw)
    return ModelQueuedRequestEntry.model_validate(fields)


def _decide(
    runner: ModelQueuedRequestEntry,
    candidate: ModelQueuedRequestEntry,
    contained: bool | None = True,
    same_work: bool = True,
) -> bool:
    return (
        HandlerQueuedTailFold()
        .handle(
            ModelQueuedTailFoldRequest(
                runner=runner,
                candidate=candidate,
                same_work=same_work,
                contained_in_runner=contained,
                now=NOW,
            )
        )
        .carried
    )


RUNNER = _entry("gha/omnibase_infra/pr-1", "c" * 40)


def test_an_infra_merge_at_or_behind_the_build_is_carried() -> None:
    assert _decide(RUNNER, _entry("gha/omnibase_infra/pr-2", "a" * 40)) is True


@pytest.mark.parametrize("contained", [False, None])
def test_a_sha_not_shown_to_be_behind_the_build_is_not_carried(
    contained: bool | None,
) -> None:
    assert (
        _decide(RUNNER, _entry("gha/omnibase_infra/pr-2", "a" * 40), contained) is False
    )


def test_a_sibling_merge_requested_before_the_build_starts_is_carried() -> None:
    sibling = _entry(
        "gha/omnimarket/pr-3", "a" * 40, requested_at=NOW - timedelta(minutes=5)
    )
    assert _decide(RUNNER, sibling) is True


@pytest.mark.parametrize("delta", [timedelta(0), timedelta(seconds=1)])
def test_a_sibling_merge_requested_at_or_after_the_start_is_not_carried(
    delta: timedelta,
) -> None:
    sibling = _entry("gha/omnimarket/pr-3", "a" * 40, requested_at=NOW + delta)
    assert _decide(RUNNER, sibling) is False


def test_a_sibling_merge_with_no_stamp_is_not_carried() -> None:
    assert _decide(RUNNER, _entry("gha/omnimarket/pr-3", "a" * 40)) is False


def test_a_sibling_merge_is_not_carried_by_a_build_of_a_service_subset() -> None:
    sibling = _entry(
        "gha/omnimarket/pr-3", "a" * 40, requested_at=NOW - timedelta(minutes=5)
    )
    assert (
        _decide(_entry("gha/omnibase_infra/pr-1", "c" * 40, services=("x",)), sibling)
        is False
    )


def test_a_command_that_is_not_the_same_work_is_not_carried() -> None:
    candidate = _entry("gha/omnibase_infra/pr-2", "a" * 40)
    assert _decide(RUNNER, candidate, same_work=False) is False


def test_a_deliberate_request_is_never_carried() -> None:
    assert _decide(RUNNER, _entry("operator-manual", "a" * 40)) is False
