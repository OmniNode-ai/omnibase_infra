# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A runtime merge build's job is read against its push, never its exit alone (OMN-27641).

The deploy agent's job reading said ``WORKING reason=job-success`` for the first two merge
builds that pushed no tag at all: the push swallowed every failure into the agent journal.
The handler reads the job's push state: a job exit with no ``result=pushed`` row, or a pushed
tag the registry does not find, reads ``NOT_WORKING reason=no-tag-pushed`` and builds its alarm
row; a push still running inside its budget, and a pushed row not yet checked against the
registry, write no row yet.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
import yaml

from omnibase_infra.handlers.handler_deploy_job_reading import (
    HandlerDeployJobReading,
    merge_build_push_row,
)
from omnibase_infra.models.model_deploy_job_reading_request import (
    ModelDeployJobReadingRequest,
)

pytestmark = pytest.mark.unit

_NODE = (
    Path(__file__).resolve().parents[3]
    / "src/omnibase_infra/nodes/node_deploy_job_reading_effect/contract.yaml"
)
_NOW = datetime(2026, 12, 16, 7, 0, tzinfo=UTC)


def _handler() -> HandlerDeployJobReading:
    settings = yaml.safe_load(_NODE.read_text(encoding="utf-8"))["settings"]
    return HandlerDeployJobReading(settings=settings, environ={})


def _request(**fields: object) -> ModelDeployJobReadingRequest:
    base: dict[str, object] = {
        "correlation_id": uuid4(),
        "runtime_lane": "integration",
        "scope": "runtime",
        "job_outcome": "success",
        "published_at": _NOW,
        "merge_build": True,
    }
    return ModelDeployJobReadingRequest.model_validate({**base, **fields})


def test_job_success_with_no_push_row_reads_not_working() -> None:
    handler = _handler()
    request = _request()

    row = handler.build_row(request)

    assert row is not None
    assert "verdict=NOT_WORKING" in row
    assert "reason=no-tag-pushed" in row
    assert "verdict=WORKING" not in row
    alarm = handler.build_alarm_row(request)
    assert alarm is not None
    assert "alarm=merge-build-no-tag-pushed" in alarm


@pytest.mark.parametrize("push_result", ["failed", "skipped"])
def test_a_failed_or_skipped_push_reads_not_working(push_result: str) -> None:
    row = _handler().build_row(_request(push_result=push_result))

    assert row is not None
    assert "reason=no-tag-pushed" in row


def test_a_pushed_tag_the_registry_finds_reads_working() -> None:
    handler = _handler()
    request = _request(push_result="pushed", tag_in_registry=True)

    row = handler.build_row(request)

    assert row is not None
    assert "verdict=WORKING" in row
    assert "reason=job-success" in row
    assert handler.build_alarm_row(request) is None


def test_a_pushed_tag_the_registry_does_not_find_reads_not_working() -> None:
    row = _handler().build_row(_request(push_result="pushed", tag_in_registry=False))

    assert row is not None
    assert "verdict=NOT_WORKING" in row
    assert "reason=no-tag-pushed" in row


def test_a_pushed_row_not_yet_checked_against_the_registry_writes_no_row() -> None:
    assert _handler().build_row(_request(push_result="pushed")) is None


def test_a_push_inside_its_budget_writes_no_row_and_past_it_reads_not_working() -> None:
    handler = _handler()

    assert (
        handler.build_row(_request(push_result="pending", push_age_seconds=60)) is None
    )
    row = handler.build_row(_request(push_result="pending", push_age_seconds=99999))
    assert row is not None
    assert "reason=no-tag-pushed" in row


def test_a_job_that_is_not_a_merge_build_still_reads_on_its_exit() -> None:
    row = _handler().build_row(_request(merge_build=False))

    assert row is not None
    assert "verdict=WORKING" in row
    assert "reason=job-success" in row


def test_the_push_row_names_the_step_and_cuts_the_error() -> None:
    settings = yaml.safe_load(_NODE.read_text(encoding="utf-8"))["settings"]

    row = merge_build_push_row(
        settings,
        moment=_NOW,
        job="job-1",
        sha="a" * 40,
        result="failed",
        step="migrate-build",
        error="x" * 500,
    )

    cells = dict(c.split("=", 1) for c in row.split(" | ") if "=" in c)
    assert cells["src"] == "merge-build-push"
    assert cells["result"] == "failed"
    assert cells["step"] == "migrate-build"
    assert len(cells["error"]) == 200
