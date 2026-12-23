# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The contract-routed decision on a slot release that does not finish (OMN-18896)."""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.handlers.prepr_teardown_slot import stuck_release
from omnibase_infra.handlers.prepr_teardown_slot.handler_stuck_release import (
    HandlerStuckRelease,
)
from omnibase_infra.models.prepr_slot.model_stuck_release_request import (
    ModelStuckReleaseRequest,
)
from omnibase_infra.models.prepr_slot.model_stuck_release_result import (
    ModelStuckReleaseResult,
)

pytestmark = pytest.mark.unit

HANDLERS = Path(str(stuck_release.__file__)).resolve().parent
NODE = HANDLERS.parents[1] / "nodes" / "node_prepr_teardown_slot"
BOUND = stuck_release.ALARM_AFTER_S


def _tick(
    verdict: str,
    now: float,
    before: ModelStuckReleaseResult | None = None,
    holder: str | None = "run-a",
) -> ModelStuckReleaseResult:
    request: dict[str, Any] = {
        "verdict": verdict,
        "holder": holder,
        "now": now,
        "episode": before.episode if before else None,
    }
    return HandlerStuckRelease().handle(ModelStuckReleaseRequest(**request))


def test_the_contract_routes_to_the_handler() -> None:
    contract = yaml.safe_load((NODE / "contract.yaml").read_text(encoding="utf-8"))
    (route,) = contract["handler_routing"]["handlers"]
    module = importlib.import_module(route["handler"]["module"])
    assert getattr(module, route["handler"]["name"]) is HandlerStuckRelease


def test_an_episode_opens_at_the_first_unfinished_tick_and_falls_due_once_past_the_bound() -> (
    None
):
    first = _tick("INCOMPLETE", 100.0)
    assert first.episode is not None
    assert first.episode.since == 100.0
    assert not first.alarm_due
    assert not _tick("INCOMPLETE", 100.0 + BOUND - 1, first).alarm_due
    assert _tick("INCOMPLETE", 100.0 + BOUND, first).alarm_due
    raised = first.model_copy(
        update={"episode": first.episode.model_copy(update={"raised": True})}
    )
    assert not _tick("INCOMPLETE", 100.0 + 9 * BOUND, raised).alarm_due


def test_an_unreadable_lease_stays_in_the_episode_already_open() -> None:
    first = _tick("INCOMPLETE", 0.0)
    assert _tick("UNKNOWN", BOUND, first, holder=None).alarm_due


def test_a_busy_slot_opens_no_episode() -> None:
    assert _tick("BUSY", 0.0).episode is None


@pytest.mark.parametrize("verdict", ["REAPED", "ABSENT", "HELD"])
def test_a_released_or_leased_slot_ends_the_episode(verdict: str) -> None:
    assert _tick(verdict, BOUND, _tick("INCOMPLETE", 0.0)).episode is None


@pytest.mark.parametrize("name", ["slot_servers.py", "stuck_release.py"])
def test_what_the_snapshot_loads_by_path_is_standard_library_only(name: str) -> None:
    tree = ast.parse((HANDLERS / name).read_text(encoding="utf-8"))
    roots = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert roots <= set(sys.stdlib_module_names)
