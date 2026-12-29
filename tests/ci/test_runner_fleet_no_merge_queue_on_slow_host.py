# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28604: the slow lab host is declared no merge queue runner.

Merge queue groups were dropped at the time limit on that host, whose processor is about three times slower for these
jobs, and the reserved label was taken off its four runners by hand. A declaration that still holds them there would let
a reconcile put the label back. This file refuses a ``merge-queue`` runner declared on that host, on the host row or on
any pool of it, under any prefix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    ModelRunnerFleetConfig,
)

pytestmark = pytest.mark.unit

FLEET = Path(__file__).resolve().parents[2] / "config" / "runner_fleet.yaml"
SLOW_HOST = "h053"
QUEUE_CLASS = "merge-queue"


def _document() -> dict[str, Any]:
    return cast("dict[str, Any]", yaml.safe_load(FLEET.read_text(encoding="utf-8")))


def _row(document: dict[str, Any]) -> dict[str, Any]:
    return next(row for row in document["hosts"] if row["host"] == SLOW_HOST)


def _assert_no_merge_queue_runner(document: dict[str, Any]) -> None:
    config = ModelRunnerFleetConfig.model_validate(document)
    host = next(h for h in config.hosts if h.host == SLOW_HOST)
    declared = host.declared_count(QUEUE_CLASS)
    assert declared == 0, f"{declared} merge queue runners declared on the slow host"


def test_the_slow_host_is_declared_no_merge_queue_runner() -> None:
    _assert_no_merge_queue_runner(_document())


@pytest.mark.parametrize("prefix", ["hp053-ci-mq-runner", "another-queue-runner"])
def test_a_merge_queue_pool_added_on_the_slow_host_is_refused(prefix: str) -> None:
    """The failing control: the same fleet with four queue runners put back on the slow host."""
    document = _document()
    row = _row(document)
    row["pools"] = [
        p for p in row.get("pools", []) if p["runner_name_prefix"] != prefix
    ] + [{"runner_name_prefix": prefix, "expected_count": 4, "classes": [QUEUE_CLASS]}]
    with pytest.raises(AssertionError, match="4 merge queue runners declared"):
        _assert_no_merge_queue_runner(document)


def test_the_merge_queue_class_added_to_the_slow_host_row_is_refused() -> None:
    document = _document()
    row = _row(document)
    row["classes"] = [*row["classes"], QUEUE_CLASS]
    with pytest.raises(AssertionError, match="merge queue runners declared"):
        _assert_no_merge_queue_runner(document)
