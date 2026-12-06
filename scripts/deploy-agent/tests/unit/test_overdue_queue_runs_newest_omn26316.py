# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Queued overdue dev builds run the newest ref, not the oldest (OMN-26316).

THE RECORD
----------
2026-12-05 on h201: the dev lane was rebuilt at 13:08Z and 14:00Z from omnibase_infra
``a61f72842`` and then ``d51fe04ad``, six and then four merges behind ``origin/dev``,
although the agent's own clone read the newer head. Every command of
``agent/overdue-dev-merge-build`` carries a rollback declaration of its own actor, which the
lineage fence answers as ``rollback_declared``, and that verdict did not permit coalescing:
the look-ahead was emptied before ``plan_coalesce`` ran (the journal holds no ``coalesce:``
line for the day, the control topic stood 13 commands deep, and each job read ``superseded=0``).
So the queue ran first in, first out, one command per recreate window, each at the ref it
was published with.

WHAT THESE TESTS PIN
--------------------
* The overdue commands queued behind an overdue head fold into the newest one, which runs.
* An operator's rollback head never lets the commands behind it fold.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from deploy_agent.consumer import DeployConsumer
from deploy_agent.events import EnumRuntimeLane, ModelRebuildRequested
from deploy_agent.job_state import JobStore
from deploy_agent.lineage_fence import ModelRunningBuild

pytestmark = pytest.mark.unit

TOPIC = "onex.cmd.deploy.rebuild-requested.v1"
TRACKING = "origin/dev"
OVERDUE = "agent/overdue-dev-merge-build"

RUNNING = "1111111" + "0" * 33
OLDEST = "d51fe04a" + "1" * 32
MIDDLE = "d0c6123c" + "2" * 32
NEWEST = "743dc080" + "3" * 32
_LINE = [RUNNING, OLDEST, MIDDLE, NEWEST]
_REFS = {TRACKING: NEWEST}


def contains(earlier: str, later: str) -> bool | None:
    earlier = _REFS.get(earlier, earlier)
    later = _REFS.get(later, later)
    if earlier not in _LINE or later not in _LINE:
        return None
    return _LINE.index(earlier) <= _LINE.index(later)


def _command(git_ref: str, *, actor: str = OVERDUE) -> ModelRebuildRequested:
    return ModelRebuildRequested.model_validate(
        {
            "correlation_id": uuid4(),
            "requested_by": actor,
            "scope": "runtime",
            "runtime_lane": "dev",
            "build_source": "workspace",
            "git_ref": git_ref,
            "rollback": {
                "actor": actor,
                "reason": "merge d51fe04a had no dev build by 2026-12-05T11:02:50+00:00",
            },
        }
    )


def _message(cmd: ModelRebuildRequested, offset: int) -> SimpleNamespace:
    return SimpleNamespace(
        value=cmd.model_dump(mode="json") | {"_signature": "a" * 64},
        topic=TOPIC,
        partition=0,
        offset=offset,
        key=None,
        timestamp=None,
    )


def _consumer(store: JobStore) -> DeployConsumer:
    consumer = DeployConsumer.__new__(DeployConsumer)
    consumer.consumer = Mock()
    consumer.job_store = store
    consumer.allowed_lanes = frozenset({EnumRuntimeLane.DEV})
    consumer.supersede_lanes = frozenset({EnumRuntimeLane.DEV})
    consumer.self_update_hook = lambda rewind: None
    consumer.ancestry_resolver = contains
    consumer.running_build = Mock(return_value=ModelRunningBuild(infra_ref=RUNNING))
    consumer.ref_resolver = _REFS.get
    consumer.tracking_ref = TRACKING
    consumer.notices = []
    consumer.on_rejected = consumer.notices.append
    return consumer


def _process_head(
    consumer: DeployConsumer, queued: list[ModelRebuildRequested]
) -> tuple[ModelRebuildRequested | None, str | None]:
    messages = [_message(c, 100 + i) for i, c in enumerate(queued)]
    with patch("deploy_agent.consumer.verify_command", return_value=True):
        return consumer._process_message(messages[0], lookahead=messages[1:])


def test_queued_overdue_builds_fold_into_the_newest_ref(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    queued = [_command(OLDEST), _command(MIDDLE), _command(NEWEST)]

    accepted, reason = _process_head(_consumer(store), queued)

    assert reason is None
    assert accepted is not None
    assert accepted.git_ref == NEWEST
    assert sorted(job.status for job in store._jobs()) == [
        "accepted",
        "superseded",
        "superseded",
    ]


def test_a_head_declaring_an_operators_rollback_folds_nothing(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    queued: list[Any] = [
        _command(OLDEST, actor="operator/lane"),
        _command(NEWEST),
    ]

    accepted, _ = _process_head(_consumer(store), queued)

    assert accepted is not None
    assert accepted.git_ref == OLDEST
    assert [job.status for job in store._jobs()] == ["accepted"]
