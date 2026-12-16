# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A runtime merge build's job reading follows its push, end to end (OMN-27641).

Drives the job-reading handler with the node contract read from disk and the push
row the deploy agent publishes: the golden chain (a pushed row the registry finds)
reads WORKING; the error chain (a job that exited success with no pushed row, or a
tag the registry does not find) reads NOT_WORKING reason=no-tag-pushed and builds
the alarm row.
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

pytestmark = pytest.mark.integration

_NODE = (
    Path(__file__).resolve().parents[3]
    / "src/omnibase_infra/nodes/node_deploy_job_reading_effect/contract.yaml"
)
_NOW = datetime(2026, 12, 16, 7, 0, tzinfo=UTC)


def _settings() -> dict[str, object]:
    return yaml.safe_load(_NODE.read_text(encoding="utf-8"))["settings"]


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


def test_pushed_row_found_in_registry_reads_working() -> None:
    handler = HandlerDeployJobReading(settings=_settings(), environ={})
    push = merge_build_push_row(
        _settings(), moment=_NOW, job="job-1", sha="a" * 40, result="pushed"
    )
    assert "result=pushed" in push

    row = handler.build_row(_request(push_result="pushed", tag_in_registry=True))

    assert row is not None
    assert "verdict=WORKING" in row


def test_success_exit_with_no_pushed_row_reads_no_tag_pushed() -> None:
    handler = HandlerDeployJobReading(settings=_settings(), environ={})
    request = _request()

    row = handler.build_row(request)

    assert row is not None
    assert "reason=no-tag-pushed" in row
    assert handler.build_alarm_row(request) is not None
