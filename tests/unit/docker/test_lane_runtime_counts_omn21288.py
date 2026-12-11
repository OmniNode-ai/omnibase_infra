# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-21288 (one-runtime plan T23): no lab lane runs more application containers than declared.

``config/validation/lane_runtime_counts.yaml`` holds, per lab lane, the number of application
containers a ``docker ps`` read named and the budget the lane may run. This file fails when

* a lane runs more containers than its budget (a lane running more than it declared),
* a budget sits above the count (a stale budget that would admit a regrown container),
* a budget or a target is above what the merge base declared (the data only shrinks),
* a lane is listed twice, or
* a cloud namespace entry carries neither a reading nor the reason it has none.

The pure checks (:func:`judge`) run over fixture data first, so each refusal has a control
that passes without the planted fault, then over the real data file.
``STACK_SHAPE_BASE_REF`` names the merge base (CI sets it; the hook leaves it at ``HEAD``),
as in ``tests/unit/validation/test_checker_stack_shape.py``.
"""

from __future__ import annotations

import copy
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
_DATA = Path("config/validation/lane_runtime_counts.yaml")


def _load(text: str) -> dict[str, Any]:
    loaded = yaml.safe_load(text)
    assert isinstance(loaded, dict)
    return loaded


def _lanes(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    lanes = data["lab_lanes"]
    assert isinstance(lanes, list)
    return lanes


def judge(data: Mapping[str, Any], base: Mapping[str, Any] | None) -> list[str]:
    """Every way ``data`` runs more than it declares, or grows against ``base``."""
    problems: list[str] = []
    seen: set[str] = set()
    base_lanes = {b["lane"]: b for b in _lanes(base)} if base else {}
    for lane in _lanes(data):
        name = lane["lane"]
        count = int(lane["application_count"])
        budget = int(lane["application_budget"])
        target = int(lane["target"])
        if name in seen:
            problems.append(f"{name}: listed twice")
        seen.add(name)
        if count > budget:
            problems.append(
                f"{name}: runs {count} application containers, budget {budget}"
            )
        if count < budget:
            problems.append(
                f"{name}: budget {budget} is above the {count} read (stale)"
            )
        if target < 1 or target > budget:
            problems.append(f"{name}: target {target} outside 1..{budget}")
        before = base_lanes.get(name)
        if before is not None:
            for key in ("application_budget", "target"):
                if int(lane[key]) > int(before[key]):
                    problems.append(
                        f"{name}: {key} grew from {before[key]} to {lane[key]}"
                    )
    for entry in data.get("cloud_namespaces") or []:
        if "unread_reason" in entry:
            if not str(entry["unread_reason"]).strip():
                problems.append(f"{entry['namespace']}: empty unread_reason")
        elif not all(k in entry for k in ("read_at", "application_budget", "target")):
            problems.append(f"{entry['namespace']}: no reading and no unread_reason")
    return problems


def _base(ref: str | None) -> dict[str, Any] | None:
    if not ref:
        return None
    shown = subprocess.run(
        ["git", "-C", str(_ROOT), "show", f"{ref}:{_DATA.as_posix()}"],
        capture_output=True,
        text=True,
        check=False,
        env=scrub_git_location_env(),
    )
    return _load(shown.stdout) if shown.returncode == 0 else None


_FIXTURE = """
schema_version: "1.0.0"
lab_lanes:
  - lane: lane-a
    target: 1
    application_budget: 2
    application_count: 2
cloud_namespaces:
  - namespace: ns
    unread_reason: not readable
"""


def _fixture() -> dict[str, Any]:
    return _load(_FIXTURE)


def test_fixture_at_budget_passes() -> None:
    assert judge(_fixture(), None) == []


def test_lane_running_one_more_than_declared_fails() -> None:
    data = _fixture()
    _lanes(data)[0]["application_count"] = 3
    assert judge(data, None) == ["lane-a: runs 3 application containers, budget 2"]


def test_budget_above_the_count_is_stale() -> None:
    data = _fixture()
    _lanes(data)[0]["application_budget"] = 3
    assert judge(data, None) == ["lane-a: budget 3 is above the 2 read (stale)"]


def test_budget_grown_against_the_base_fails() -> None:
    base = _fixture()
    head = copy.deepcopy(base)
    _lanes(head)[0]["application_count"] = 3
    _lanes(head)[0]["application_budget"] = 3
    assert judge(head, base) == ["lane-a: application_budget grew from 2 to 3"]


def test_budget_shrunk_against_the_base_passes() -> None:
    base = _fixture()
    head = copy.deepcopy(base)
    _lanes(head)[0]["application_count"] = 1
    _lanes(head)[0]["application_budget"] = 1
    assert judge(head, base) == []


def test_lane_listed_twice_fails() -> None:
    data = _fixture()
    _lanes(data).append(copy.deepcopy(_lanes(data)[0]))
    assert judge(data, None) == ["lane-a: listed twice"]


def test_cloud_namespace_without_reading_or_reason_fails() -> None:
    data = _fixture()
    data["cloud_namespaces"] = [{"namespace": "ns"}]
    assert judge(data, None) == ["ns: no reading and no unread_reason"]


def test_real_data_runs_no_lane_over_its_declared_count() -> None:
    data = _load((_ROOT / _DATA).read_text(encoding="utf-8"))
    base = _base(os.environ.get("STACK_SHAPE_BASE_REF", "HEAD"))
    assert judge(data, base) == []


def test_real_data_covers_the_lanes_the_plan_counts() -> None:
    """Positive control: the read holds five lanes, and the planted-over control bites on it."""
    data = _load((_ROOT / _DATA).read_text(encoding="utf-8"))
    assert len(_lanes(data)) == 5
    planted = copy.deepcopy(data)
    _lanes(planted)[0]["application_count"] += 1
    assert judge(planted, None) != []
