# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A queued dev rebuild command is not left waiting behind other repositories' commands (OMN-26369).

THE RECORD
----------
omnibase_infra#6582 merged to dev and no build-decision row existed for 91 minutes: its command sat
in the agent's queue behind commands for other repositories, and nothing the agent wrote said so.

WHERE SIBLINGS ARE STAGED
-------------------------
A workspace build resolves every sibling at JOB START, not at pins fixed when the command was made:
``stage_workspace.sh`` is handed ``--follow-dev-tag`` for each sibling and the executor exports
``DEPLOY_SIBLING_REFS`` only when the command carries ``sibling_tags`` (the stability follow). The
first class below pins that, because the fold below relies on it: a build that starts now carries
every sibling merge that was published before it started.

WHAT IS PINNED
--------------
* a command queued behind a build that starts now is folded into it when its sha is an ancestor of
  what that build stages, across the infra ref and the siblings resolved at job start;
* the fold is a prefix: the first command the build does not carry ends it;
* a command that waited past the age cap is promoted to next, and no newer command replaces it;
* the agent emits one ``queued_behind`` row, with position and earliest start, per command that
  stays queued.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from deploy_agent import agent as agent_mod
from deploy_agent.agent import JOB_READING
from deploy_agent.coalesce import (
    EnumCoalesceRefusal,
    ModelQueuedCommand,
    ModelSupersession,
    entry,
    plan_coalesce,
)
from deploy_agent.events import EnumRuntimeLane, ModelRebuildRequested
from deploy_agent.executor import DeployExecutor, load_dev_boot_guard
from deploy_agent.job_state import JobStore
from kafka import TopicPartition

from .test_deploy_agent_coalesce_omn18143 import (
    SHA_A,
    SHA_B,
    SHA_C,
    TOPIC,
    _committed,
    _consumer,
    _message,
)
from .test_dev_merge_build_decision_trigger_row_omn26431 import (
    _dev_agent,
    _fake_append,
    _rows,
)

pytestmark = pytest.mark.unit

runtime_mod = load_dev_boot_guard(JOB_READING)

NOW = datetime(2026, 12, 8, 6, 0, tzinfo=UTC)
DEV = frozenset({EnumRuntimeLane.DEV})


def _cmd(
    sha: str, by: str = "gha/omnimarket/pr-7", **extra: Any
) -> ModelRebuildRequested:
    from uuid import uuid4

    payload: dict[str, Any] = {
        "correlation_id": uuid4(),
        "requested_by": by,
        "scope": "full",
        "runtime_lane": "dev",
        "build_source": "workspace",
        "git_ref": sha,
    }
    payload.update(extra)
    return ModelRebuildRequested.model_validate(payload)


def _queued(cmd: ModelRebuildRequested, offset: int) -> ModelQueuedCommand:
    return ModelQueuedCommand(command=cmd, partition=0, offset=offset)


def _carried(plan: Any, queued: list[ModelQueuedCommand], contains: Any) -> Any:
    """The supersessions the starting build's carry adds behind ``plan``'s runner."""
    tail = [q for q in queued if q.offset > plan.runner.offset]
    return tuple(
        entry["carried_tail"](ModelSupersession, plan.runner, tail, contains, NOW)
    )


def _only(pairs: set[tuple[str, str]]) -> Any:
    return lambda earlier, later: (earlier, later) in pairs


class TestSiblingsAreStagedAtJobStart:
    """The premise of the fold, read from the agent code rather than assumed."""

    def test_the_staging_script_is_told_to_follow_each_siblings_newest_dev_tag(
        self,
    ) -> None:
        script = (
            Path(__file__).resolve().parents[4]
            / "scripts/runtime_build/stage_workspace.sh"
        ).read_text(encoding="utf-8")
        assert '--follow-dev-tag "${repo}"' in script

    def test_no_sibling_pin_is_exported_unless_the_command_carries_tags(
        self, tmp_path: Path
    ) -> None:
        script = tmp_path / "scripts/runtime_build/stage_workspace.sh"
        script.parent.mkdir(parents=True)
        script.write_text("#!/bin/bash\n", encoding="utf-8")
        seen: list[dict[str, str]] = []

        def run(*args: Any, **kwargs: Any) -> Any:
            seen.append(kwargs["env"])
            return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        with patch("deploy_agent.executor.subprocess.run", side_effect=run):
            DeployExecutor._stage_workspace(str(tmp_path), str(tmp_path), SHA_A)
            DeployExecutor._stage_workspace(
                str(tmp_path),
                str(tmp_path),
                SHA_A,
                sibling_tags={"omnimarket": "dev-20261208060000-" + "a" * 12},
            )
        assert "DEPLOY_SIBLING_REFS" not in seen[0]
        assert seen[1]["DEPLOY_SIBLING_REFS"].startswith("omnimarket=dev-")


class TestACommandTheStartingBuildCarriesIsFolded:
    def test_an_infra_sha_that_is_an_ancestor_of_the_runner_is_folded(self) -> None:
        head, tail = (
            _cmd(SHA_C, "gha/omnimarket/pr-7"),
            _cmd(SHA_A, "gha/omnibase_infra/pr-1"),
        )
        queued = [_queued(head, 10), _queued(tail, 11)]
        contains = _only({(SHA_A, SHA_C)})
        plan = plan_coalesce(queued, contains=contains)
        assert plan.superseded == (), "the plain scan ends the group at the older sha"

        folded = _carried(plan, queued, contains)
        assert [s.superseded.command.correlation_id for s in folded] == [
            tail.correlation_id
        ]
        assert folded[0].superseded_by_correlation_id == head.correlation_id
        assert folded[0].by_containment is True

    def test_an_infra_sha_the_runner_lacks_is_not_folded(self) -> None:
        head, tail = (
            _cmd(SHA_A, "gha/omnimarket/pr-7"),
            _cmd(SHA_C, "gha/omnibase_infra/pr-1"),
        )
        queued = [_queued(head, 10), _queued(tail, 11)]
        plan = plan_coalesce(queued, contains=_only(set()))
        assert _carried(plan, queued, _only(set())) == ()

    def test_a_sibling_command_published_before_the_job_started_is_folded(self) -> None:
        head = _cmd(SHA_C, "gha/omnibase_infra/pr-1")
        tail = _cmd(
            SHA_A, "gha/omnimarket/pr-7", requested_at=NOW - timedelta(minutes=9)
        )
        queued = [_queued(head, 10), _queued(tail, 11)]
        contains = _only({(SHA_A, SHA_C)})
        plan = plan_coalesce(queued, contains=contains)
        folded = _carried(plan, queued, contains)
        assert len(folded) == 1

    def test_a_sibling_command_published_after_the_job_started_is_not_folded(
        self,
    ) -> None:
        head = _cmd(SHA_C, "gha/omnibase_infra/pr-1")
        tail = _cmd(
            SHA_A, "gha/omnimarket/pr-7", requested_at=NOW + timedelta(seconds=1)
        )
        queued = [_queued(head, 10), _queued(tail, 11)]
        contains = _only({(SHA_A, SHA_C)})
        plan = plan_coalesce(queued, contains=contains)
        assert _carried(plan, queued, contains) == ()

    def test_a_sibling_command_with_no_publish_time_is_not_folded(self) -> None:
        head = _cmd(SHA_C, "gha/omnibase_infra/pr-1")
        tail = _cmd(SHA_A, "gha/omnimarket/pr-7")
        queued = [_queued(head, 10), _queued(tail, 11)]
        contains = _only({(SHA_A, SHA_C)})
        plan = plan_coalesce(queued, contains=contains)
        assert _carried(plan, queued, contains) == ()

    @pytest.mark.parametrize(
        "extra",
        [
            {"requested_by": "operator-manual"},
            {"scope": "core"},
            {
                "runtime_lane": next(
                    lane.value
                    for lane in EnumRuntimeLane
                    if lane is not EnumRuntimeLane.DEV
                )
            },
            {"image_digest": "sha256:" + "a" * 64},
        ],
    )
    def test_a_command_that_is_not_the_same_work_is_not_folded(
        self, extra: dict[str, Any]
    ) -> None:
        head = _cmd(SHA_C, "gha/omnibase_infra/pr-1")
        tail = _cmd(SHA_A, "gha/omnibase_infra/pr-2", **extra)
        queued = [_queued(head, 10), _queued(tail, 11)]
        contains = _only({(SHA_A, SHA_C)})
        plan = plan_coalesce(queued, contains=contains)
        assert _carried(plan, queued, contains) == ()

    def test_the_fold_is_a_prefix_the_first_uncarried_command_ends_it(self) -> None:
        head = _cmd(SHA_C, "gha/omnibase_infra/pr-1")
        carried = _cmd(SHA_A, "gha/omnibase_infra/pr-2")
        blocker = _cmd(SHA_B, "gha/omnibase_infra/pr-3")
        also_carried = _cmd(SHA_A, "gha/omnibase_infra/pr-4")
        queued = [
            _queued(c, 10 + i)
            for i, c in enumerate((head, carried, blocker, also_carried))
        ]
        contains = _only({(SHA_A, SHA_C)})
        plan = plan_coalesce(queued, contains=contains)
        folded = _carried(plan, queued, contains)
        assert [s.superseded.command.correlation_id for s in folded] == [
            carried.correlation_id
        ]


class TestTheConsumerFoldsTheTailAndCommitsThroughIt:
    def test_a_carried_command_is_recorded_and_its_offset_committed(
        self, tmp_path: Any
    ) -> None:
        store = JobStore(state_dir=tmp_path / "jobs")
        announced: list[Any] = []
        head, tail = (
            _cmd(SHA_C, "gha/omnimarket/pr-7"),
            _cmd(SHA_A, "gha/omnibase_infra/pr-1"),
        )
        consumer = _consumer(
            store,
            ancestry_resolver=_only({(SHA_A, SHA_C)}),
            on_superseded=announced.append,
        )
        consumer.consumer.poll.return_value = {
            TopicPartition(TOPIC, 0): [_message(head, 290), _message(tail, 291)]
        }

        with patch("deploy_agent.consumer.verify_command", return_value=True):
            accepted, reason = consumer.poll_and_accept()

        assert reason is None
        assert accepted is not None and accepted.correlation_id == head.correlation_id
        record = store.load(tail.correlation_id)
        assert record is not None and record.status == "superseded"
        assert record.superseded_by_correlation_id == head.correlation_id
        assert len(announced) == 1
        assert _committed(consumer) == [292], "through the folded tail, not the runner"

    def test_a_command_that_stays_queued_is_reported_with_position_and_start(
        self, tmp_path: Any
    ) -> None:
        store = JobStore(state_dir=tmp_path / "jobs")
        rows: list[tuple[ModelRebuildRequested, int, datetime | None]] = []
        head = _cmd(SHA_A, "gha/omnimarket/pr-7")
        stays = _cmd(SHA_B, "gha/omnibase_infra/pr-9", scope="core")
        consumer = _consumer(
            store,
            ancestry_resolver=_only(set()),
            on_queued_behind=lambda cmd, position, start: rows.append(
                (cmd, position, start)
            ),
        )
        consumer.consumer.poll.return_value = {
            TopicPartition(TOPIC, 0): [_message(head, 290), _message(stays, 291)]
        }

        with patch("deploy_agent.consumer.verify_command", return_value=True):
            consumer.poll_and_accept()

        assert [(c.correlation_id, p) for c, p, _ in rows] == [
            (stays.correlation_id, 1)
        ]
        assert rows[0][2] is None, "no completed job to take a service time from"


class TestAnAgedCommandIsPromotedToNext:
    def _lane(self, head_age: timedelta) -> Any:
        head = _cmd(SHA_A, "gha/omnimarket/pr-7", requested_at=NOW - head_age)
        newer = _cmd(
            SHA_B, "gha/omnibase_infra/pr-9", requested_at=NOW - timedelta(minutes=1)
        )
        return (
            head,
            newer,
            plan_coalesce(
                [_queued(head, 10), _queued(newer, 11)],
                contains=_only(set()),
                supersede_lanes=DEV,
                now=NOW,
            ),
        )

    def test_a_command_older_than_the_cap_runs_next_and_is_not_replaced(self) -> None:
        head, _newer, plan = self._lane(timedelta(hours=1, seconds=1))
        assert plan.runner.command.correlation_id == head.correlation_id
        assert plan.superseded == ()
        assert plan.stop_reason is EnumCoalesceRefusal.AGED_HEAD

    def test_a_command_inside_the_cap_is_replaced_by_the_newer_one(self) -> None:
        _head, newer, plan = self._lane(timedelta(hours=1, seconds=-1))
        assert plan.runner.command.correlation_id == newer.correlation_id
        assert plan.superseded_count == 1

    def test_without_a_clock_nothing_is_aged(self) -> None:
        head = _cmd(SHA_A, requested_at=NOW - timedelta(hours=5))
        newer = _cmd(SHA_B, "gha/omnibase_infra/pr-9")
        plan = plan_coalesce(
            [_queued(head, 10), _queued(newer, 11)],
            contains=_only(set()),
            supersede_lanes=DEV,
        )
        assert plan.runner.command.correlation_id == newer.correlation_id


@pytest.fixture
def route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The agent's append route (the variables the node contract names) and a state dir."""
    command, sink = _fake_append(tmp_path)
    settings = runtime_mod.load_settings(agent_mod)
    monkeypatch.setenv(settings["append_command_env"], command)
    monkeypatch.setenv(settings["host_name_env"], "lab-host")
    monkeypatch.setattr(agent_mod, "STATE_DIR", tmp_path / "agent-state")
    (tmp_path / "agent-state").mkdir()
    runtime_mod._refs.clear()
    runtime_mod._not_routed_read.clear()
    return sink


class TestTheQueuedBehindRow:
    def test_the_row_carries_position_and_earliest_start(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: Path
    ) -> None:
        agent = _dev_agent(tmp_path, monkeypatch)
        cmd = _cmd(SHA_B, "gha/omnibase_infra/pr-6582")
        start = NOW + timedelta(minutes=56)

        agent._job_reading("record_queued_behind", cmd, 2, start)

        rows = [
            r for r in _rows(route, "omnibase_infra") if r["result"] == "queued_behind"
        ]
        assert len(rows) == 1, f"no queued-behind row reached the ledger: {rows}"
        row = rows[0]
        assert row["trigger_sha"] == SHA_B
        assert row["class"] == "PUBLISHED"
        assert row["position"] == "2"
        assert row["earliest_start"] == "2026-12-08T06:56:00Z"
        assert row["correlation"] == str(cmd.correlation_id)

    def test_an_unknown_service_time_says_unknown(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: Path
    ) -> None:
        agent = _dev_agent(tmp_path, monkeypatch)
        agent._job_reading(
            "record_queued_behind", _cmd(SHA_B, "gha/omnibase_infra/pr-1"), 1, None
        )
        rows = _rows(route, "omnibase_infra")
        assert rows[0]["earliest_start"] == "unknown"

    def test_a_deliberate_request_writes_no_row(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: Path
    ) -> None:
        agent = _dev_agent(tmp_path, monkeypatch)
        agent._job_reading(
            "record_queued_behind", _cmd(SHA_B, "operator-manual"), 1, None
        )
        assert _rows(route) == []


def test_the_agent_hands_the_consumer_the_row_writer() -> None:
    source = Path(agent_mod.__file__).read_text(encoding="utf-8")
    assert '"record_queued_behind"' in source and "on_queued_behind=" in source
