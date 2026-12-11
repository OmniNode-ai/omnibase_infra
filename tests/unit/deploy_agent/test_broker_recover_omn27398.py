# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A saturated dev broker is recovered by a local trigger, not a bus publish (OMN-27398).

MEASURED 2026-12-11 on the lab dev lane: the dev broker's healthcheck read ``NOT_READY``
with ``group_not_synced`` and its log showed a 1277-task Kafka queue. Deploy job 71ebd383
then failed on its post-build ledger write (no answer in 30 s on 3 attempts) and a
re-trigger hung on publish. The only broker path was a ``scope=core`` command, which needs
a working publish, so the broker that refused publishes could not be recovered through any
declared path.

The action is triggered by a file the agent reads on its own idle tick, restarts the dev
broker container, waits for its docker health, and refuses a prod or stability broker with
a typed error.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from omnibase_infra.nodes.node_deploy_job_reading_effect import (
    runtime_broker_recover as recover,
)
from omnibase_infra.nodes.node_deploy_job_reading_effect.runtime_broker_recover import (
    BROKER_RECOVER_TRIGGER,
    BrokerRecoverRefusedError,
    BrokerRecoverUnhealthyError,
    ModelBrokerRecoverSettings,
    consume_trigger,
    recover_broker,
    run_pending_recover,
)

DEV_BROKER = "omnibase-infra-redpanda"
SETTINGS = ModelBrokerRecoverSettings(
    health_timeout_seconds=60, health_poll_seconds=5, docker_timeout_seconds=30
)
NOW = datetime(2026, 12, 11, 11, 0, tzinfo=UTC)


class _FakeDocker:
    """Records docker argv; ``inspect`` walks through ``health`` then repeats the last."""

    def __init__(self, health: list[str]) -> None:
        self.health = list(health)
        self.calls: list[list[str]] = []

    def __call__(
        self, argv: list[str], timeout: int
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        if argv[:2] == ["docker", "inspect"]:
            status = self.health.pop(0) if len(self.health) > 1 else self.health[0]
            return subprocess.CompletedProcess(argv, 0, stdout=f"{status}\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")


def test_broker_recover_restarts_dev_broker_and_waits_for_health() -> None:
    docker = _FakeDocker(["starting", "starting", "healthy"])
    sleeps: list[float] = []

    result = recover_broker(
        "dev",
        dev_container=DEV_BROKER,
        settings=SETTINGS,
        run=docker,
        sleep=sleeps.append,
    )

    assert docker.calls[0] == ["docker", "restart", DEV_BROKER]
    assert (result.container, result.health, result.outcome) == (
        DEV_BROKER,
        "healthy",
        "recovered",
    )
    assert sleeps == [5, 5]  # waited out the two `starting` reads


def test_broker_recover_fails_typed_when_broker_never_turns_healthy() -> None:
    ticks = iter(range(0, 1000, 20))

    with pytest.raises(BrokerRecoverUnhealthyError) as raised:
        recover_broker(
            "dev",
            dev_container=DEV_BROKER,
            settings=SETTINGS,
            run=_FakeDocker(["unhealthy"]),
            sleep=lambda _s: None,
            clock=lambda: float(next(ticks)),
        )

    assert raised.value.container == DEV_BROKER
    assert raised.value.last_health == "unhealthy"


@pytest.mark.parametrize("lane", ["prod", "stability"])
def test_broker_recover_refuses_non_dev(lane: str) -> None:
    docker = _FakeDocker(["healthy"])

    with pytest.raises(BrokerRecoverRefusedError) as raised:
        recover_broker(
            lane,
            dev_container=DEV_BROKER,
            settings=SETTINGS,
            run=docker,
            sleep=lambda _s: None,
        )

    assert raised.value.lane == lane
    assert docker.calls == []  # refused before any docker call


def test_broker_recover_trigger_is_consumed_once(tmp_path: Path) -> None:
    assert consume_trigger(tmp_path) is None
    (tmp_path / BROKER_RECOVER_TRIGGER).write_text("")
    assert consume_trigger(tmp_path) == "dev"  # an empty file means dev
    assert not (tmp_path / BROKER_RECOVER_TRIGGER).exists()
    assert consume_trigger(tmp_path) is None


def test_broker_recover_pending_trigger_records_each_outcome(tmp_path: Path) -> None:
    docker = _FakeDocker(["healthy"])

    def pending(moment: datetime) -> recover.ModelBrokerRecoverResult | None:
        return run_pending_recover(
            tmp_path,
            dev_container=DEV_BROKER,
            settings=SETTINGS,
            now=moment,
            run=docker,
            sleep=lambda _s: None,
        )

    assert pending(NOW) is None  # no trigger, no record

    (tmp_path / BROKER_RECOVER_TRIGGER).write_text(json.dumps({"lane": "prod"}))
    refused = pending(NOW)
    assert refused is not None and refused.outcome == "refused"
    assert docker.calls == []

    (tmp_path / BROKER_RECOVER_TRIGGER).write_text("")
    done = pending(NOW.replace(second=1))
    assert done is not None and done.outcome == "recovered"
    outcomes = [
        json.loads(p.read_text())["outcome"]
        for p in sorted((tmp_path / "broker-recover").glob("*.json"))
    ]
    assert outcomes == ["refused", "recovered"]


def test_broker_recover_runs_on_the_idle_tick_without_a_bus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent's tick entry restarts the dev broker from the file alone."""
    from omnibase_infra.nodes.node_deploy_job_reading_effect import (
        runtime_deploy_job_reading as caller,
    )

    docker = _FakeDocker(["healthy"])
    monkeypatch.setattr(
        recover.subprocess, "run", lambda argv, **kw: docker(argv, kw["timeout"])
    )
    monkeypatch.setattr(
        caller, "_agent", lambda: SimpleNamespace(STATE_DIR=str(tmp_path))
    )
    lane = SimpleNamespace(postgres_container="omnibase-infra-postgres")
    monkeypatch.setitem(
        sys.modules,
        "deploy_agent.executor",
        SimpleNamespace(
            lane_config_for=lambda _lane: lane,
            EnumRuntimeLane=SimpleNamespace(DEV="dev"),
        ),
    )

    assert caller.recover_broker_pending() is None  # no trigger: nothing runs
    assert docker.calls == []

    (tmp_path / BROKER_RECOVER_TRIGGER).write_text("")
    result = caller.recover_broker_pending()

    assert result is not None and result.outcome == "recovered"
    assert docker.calls[0] == ["docker", "restart", DEV_BROKER]
    assert not (tmp_path / BROKER_RECOVER_TRIGGER).exists()
