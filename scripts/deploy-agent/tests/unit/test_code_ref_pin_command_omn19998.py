# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A signed command on the deploy command topic loads a PR head once (OMN-19998).

THE FAILURE
-----------
The dev deploy agent loads its own code only through ``self_update`` along
``DEPLOY_AGENT_TRACKING_REF``. A change to the agent's code (omnibase_infra#6445)
could not be proven live before its merge: registering the code-ref pin
(OMN-23039) was a hand step on the host, and the unit's env value was the only
other lever.

THE ROUTE
---------
A command with ``command: code_ref_pin`` rides the existing command topic, signed
like every other command. ``set`` writes a ONE-SHOT pin (a named PR head, a time
limit) and runs the self-update at that job boundary, so the agent re-execs onto
the head. The agent records the sha it loaded. The pin returns to the declared ref
at the first job boundary after the load, on a ``release`` command, or when its
time limit passes. Dev only.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from deploy_agent.consumer import DeployConsumer
from deploy_agent.events import (
    EnumRejectionReason,
    EnumRuntimeLane,
    EnumSelfUpdateBoundary,
)
from deploy_agent.executor import load_dev_boot_guard

pytestmark = pytest.mark.unit

from .test_code_ref_pin_omn23039 import _PINNED_BRANCH, _Fixture

_IDLE = EnumSelfUpdateBoundary.IDLE_HEARTBEAT

code_ref_pin = load_dev_boot_guard("handler_dev_lane_code_ref_pin")
ModelCodeRefPin = sys.modules[
    "omnibase_infra.models.model_dev_lane_code_ref_pin"
].ModelDevLaneCodeRefPin

HEAD = "a" * 40
BRANCH = "omn-26788-infra-fix"
_NOW = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)


def _pin(**over: object) -> ModelCodeRefPin:
    fields: dict[str, object] = {
        "branch": BRANCH,
        "head": HEAD,
        "pr": 6445,
        "ticket": "OMN-19998",
        "registered_by": "lane-under-test",
        "registered_at": _NOW,
        "expires_at": _NOW + timedelta(hours=1),
        "one_shot": True,
    }
    fields.update(over)
    return ModelCodeRefPin(**fields)


class TestOneShotPin:
    def test_a_one_shot_pin_is_held_across_idle_heartbeats(
        self, tmp_path: Path
    ) -> None:
        code_ref_pin.write_pin(tmp_path, _pin(loaded_sha=HEAD))
        env = {code_ref_pin.ENV_STATE_DIR: str(tmp_path)}

        def clock() -> datetime:
            return _NOW

        assert (
            code_ref_pin.followed_branch("dev", env, "idle_heartbeat", clock=clock)
            == BRANCH
        )

    def test_a_loaded_one_shot_pin_returns_to_the_declared_ref_at_the_next_job_boundary(
        self, tmp_path: Path
    ) -> None:
        code_ref_pin.write_pin(tmp_path, _pin(loaded_sha=HEAD))
        env = {code_ref_pin.ENV_STATE_DIR: str(tmp_path)}
        branch = code_ref_pin.followed_branch(
            "dev", env, "post_terminal", clock=lambda: _NOW
        )
        assert branch == "dev"
        assert not code_ref_pin.pin_path(tmp_path).exists()

    def test_a_one_shot_pin_not_yet_loaded_survives_a_job_boundary(
        self, tmp_path: Path
    ) -> None:
        # The first boundary after the command still has to load the head.
        code_ref_pin.write_pin(tmp_path, _pin())
        env = {code_ref_pin.ENV_STATE_DIR: str(tmp_path)}
        branch = code_ref_pin.followed_branch(
            "dev", env, "post_terminal", clock=lambda: _NOW
        )
        assert branch == BRANCH

    def test_control_a_standing_pin_is_not_released_at_a_job_boundary(
        self, tmp_path: Path
    ) -> None:
        code_ref_pin.write_pin(tmp_path, _pin(one_shot=False, loaded_sha=HEAD))
        env = {code_ref_pin.ENV_STATE_DIR: str(tmp_path)}
        assert (
            code_ref_pin.followed_branch(
                "dev", env, "post_terminal", clock=lambda: _NOW
            )
            == BRANCH
        )

    def test_the_time_limit_returns_the_agent_by_itself(self, tmp_path: Path) -> None:
        code_ref_pin.write_pin(tmp_path, _pin(loaded_sha=HEAD))
        env = {code_ref_pin.ENV_STATE_DIR: str(tmp_path)}
        later = _NOW + timedelta(hours=2)
        assert (
            code_ref_pin.followed_branch(
                "dev", env, "idle_heartbeat", clock=lambda: later
            )
            == "dev"
        )

    def test_the_loaded_sha_is_recorded_once_the_agent_runs_the_head(
        self, tmp_path: Path
    ) -> None:
        code_ref_pin.write_pin(tmp_path, _pin())
        env = {code_ref_pin.ENV_STATE_DIR: str(tmp_path)}
        recorded = code_ref_pin.note_loaded(env, HEAD, clock=lambda: _NOW)
        assert recorded is not None and recorded.loaded_sha == HEAD
        on_disk = code_ref_pin.read_active_pin(tmp_path, _NOW)
        assert on_disk is not None and on_disk.loaded_sha == HEAD

    def test_a_different_loaded_sha_is_not_recorded(self, tmp_path: Path) -> None:
        code_ref_pin.write_pin(tmp_path, _pin())
        env = {code_ref_pin.ENV_STATE_DIR: str(tmp_path)}
        assert code_ref_pin.note_loaded(env, "b" * 40, clock=lambda: _NOW) is None
        on_disk = code_ref_pin.read_active_pin(tmp_path, _NOW)
        assert on_disk is not None and on_disk.loaded_sha == ""


def _command(**over: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "command": "code_ref_pin",
        "action": "set",
        "correlation_id": str(uuid4()),
        "requested_by": "lane-under-test",
        "runtime_lane": "dev",
        "branch": BRANCH,
        "head": HEAD,
        "pr": 6445,
        "ticket": "OMN-19998",
        "ttl_minutes": 60,
        "_signature": "s" * 64,
    }
    payload.update(over)
    return payload


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Fixture:
    root = tmp_path / "world"
    root.mkdir()
    fixture = _Fixture(root)
    monkeypatch.setenv("DEPLOY_AGENT_TRACKING_REF", "dev")
    monkeypatch.setenv("DEPLOY_AGENT_DIR", str(fixture.clone))
    return fixture


@pytest.fixture
def consumer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DeployConsumer:
    monkeypatch.setenv(code_ref_pin.ENV_STATE_DIR, str(tmp_path))
    c = DeployConsumer.__new__(DeployConsumer)
    c.consumer = Mock()
    c.job_store = Mock()
    c.job_store.has_active_job.return_value = False
    c.allowed_lanes = frozenset({EnumRuntimeLane.DEV})
    c.self_update_hook = Mock()
    c.on_rejected = Mock()
    c._commit_through = Mock(return_value=None)
    return c


def _run(consumer: DeployConsumer, payload: dict[str, object], *, signed: bool = True):
    msg = SimpleNamespace(
        value=payload,
        topic="onex.cmd.deploy.rebuild-requested.v1",
        partition=0,
        offset=7,
    )
    with patch("deploy_agent.consumer.verify_command", return_value=signed):
        return consumer._process_message(msg)


class TestPinCommand:
    def test_set_writes_a_one_shot_pin_then_self_updates_at_the_boundary(
        self, consumer: DeployConsumer, tmp_path: Path
    ) -> None:
        cmd, reason = _run(consumer, _command())
        assert (cmd, reason) == (None, None)
        pin = code_ref_pin.read_active_pin(tmp_path, datetime.now(UTC))
        assert pin is not None
        assert (pin.branch, pin.head, pin.pr, pin.one_shot) == (
            BRANCH,
            HEAD,
            6445,
            True,
        )
        assert pin.loaded_sha == ""
        assert pin.expires_at - pin.registered_at == timedelta(minutes=60)
        consumer._commit_through.assert_called_once()
        consumer.self_update_hook.assert_called_once()

    def test_the_offset_is_committed_before_the_process_image_is_replaced(
        self, consumer: DeployConsumer
    ) -> None:
        order: list[str] = []
        consumer._commit_through.side_effect = lambda *a, **k: order.append("commit")
        consumer.self_update_hook.side_effect = lambda _rewind: order.append("update")
        _run(consumer, _command())
        assert order == ["commit", "update"]

    def test_a_bad_signature_writes_no_pin(
        self, consumer: DeployConsumer, tmp_path: Path
    ) -> None:
        _cmd, reason = _run(consumer, _command(), signed=False)
        assert reason == EnumRejectionReason.INVALID_SIGNATURE.value
        assert not code_ref_pin.pin_path(tmp_path).exists()
        consumer.self_update_hook.assert_not_called()

    @pytest.mark.parametrize(
        "lane",
        [lane.value for lane in EnumRuntimeLane if lane is not EnumRuntimeLane.DEV],
    )
    def test_only_the_dev_lane_is_ever_pinned(
        self, consumer: DeployConsumer, tmp_path: Path, lane: str
    ) -> None:
        consumer.allowed_lanes = frozenset(EnumRuntimeLane)
        _cmd, reason = _run(consumer, _command(runtime_lane=lane))
        assert reason == EnumRejectionReason.INVALID_PAYLOAD.value
        assert not code_ref_pin.pin_path(tmp_path).exists()

    def test_an_agent_not_fenced_to_dev_refuses_the_command(
        self, consumer: DeployConsumer, tmp_path: Path
    ) -> None:
        consumer.allowed_lanes = frozenset({EnumRuntimeLane.PROD})
        _cmd, reason = _run(consumer, _command())
        assert reason == EnumRejectionReason.LANE_NOT_ALLOWED.value
        assert not code_ref_pin.pin_path(tmp_path).exists()

    def test_a_busy_agent_refuses_the_command(
        self, consumer: DeployConsumer, tmp_path: Path
    ) -> None:
        consumer.job_store.has_active_job.return_value = True
        _cmd, reason = _run(consumer, _command())
        assert reason == EnumRejectionReason.BUSY.value
        assert not code_ref_pin.pin_path(tmp_path).exists()

    @pytest.mark.parametrize(
        "over",
        [{"ttl_minutes": 100000}, {"ttl_minutes": 0}, {"branch": "dev"}, {"head": "x"}],
    )
    def test_an_unbounded_or_unnamed_pin_is_refused(
        self, consumer: DeployConsumer, tmp_path: Path, over: dict[str, object]
    ) -> None:
        _cmd, reason = _run(consumer, _command(**over))
        assert reason == EnumRejectionReason.INVALID_PAYLOAD.value
        assert not code_ref_pin.pin_path(tmp_path).exists()

    def test_a_second_command_releases_the_pin_and_updates_back(
        self, consumer: DeployConsumer, tmp_path: Path
    ) -> None:
        _run(consumer, _command())
        assert code_ref_pin.pin_path(tmp_path).exists()
        consumer.self_update_hook.reset_mock()
        cmd, reason = _run(consumer, _command(action="release"))
        assert (cmd, reason) == (None, None)
        assert not code_ref_pin.pin_path(tmp_path).exists()
        consumer.self_update_hook.assert_called_once()


class TestRealCloneRoundTrip:
    """The whole window over a real git clone: load, record, spend, return to dev."""

    def test_command_loads_the_head_records_it_and_returns_at_the_job_boundary(
        self,
        world: _Fixture,
        declare_loaded_code_sha,
        consumer: DeployConsumer,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(code_ref_pin.ENV_STATE_DIR, str(world.state))
        consumer.self_update_hook = lambda _rewind: None
        _run(
            consumer,
            _command(branch=_PINNED_BRANCH, head=world.branch_sha, pr=5772),
        )
        assert world.clone_head() == world.dev_sha

        # Pre-accept boundary: the agent follows the pin and re-execs onto the head.
        first = _heartbeat(declare_loaded_code_sha, world.dev_sha)
        assert world.clone_head() == world.branch_sha
        assert len(first) == 1

        # Restarted on the head: the loaded sha is recorded and the pin is held idle.
        _heartbeat(declare_loaded_code_sha, world.branch_sha, boundary=_IDLE)
        pin = code_ref_pin.read_active_pin(world.state, datetime.now(UTC))
        assert pin is not None and pin.loaded_sha == world.branch_sha
        assert world.clone_head() == world.branch_sha

        # The next job boundary spends it: the clone returns to dev, the agent re-execs.
        back = _heartbeat(declare_loaded_code_sha, world.branch_sha)
        assert world.clone_head() == world.dev_sha
        assert len(back) == 1
        assert not code_ref_pin.pin_path(world.state).exists()


def _heartbeat(declare, loaded, *, boundary=EnumSelfUpdateBoundary.POST_TERMINAL):
    from deploy_agent.executor import DeployExecutor

    declare(loaded)
    with (
        patch("os.execv") as execv,
        patch("deploy_agent.executor._uv_sync_after_pull"),
        patch("deploy_agent.executor._sync_own_unit_after_pull", return_value=None),
    ):
        DeployExecutor().self_update(boundary=boundary)
    return list(execv.call_args_list)
