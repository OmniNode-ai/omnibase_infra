# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Recover a saturated dev broker without a bus publish (OMN-27398).

The deploy agent loads this by file path (``load_dev_boot_guard``) like the node's other
host composition roots and imports nothing from ``deploy_agent``.

The only broker path used to be a ``scope=core`` command, and a command arrives by a
publish. A saturated broker refuses the publish, so it could not be recovered through any
declared path (dev broker 2026-12-11: ``group_not_synced``, a 1277-task Kafka queue, deploy
job 71ebd383 failed on its ledger write, a re-trigger hung).

The trigger is a file in the agent's own state directory, read on the agent's idle tick
(``runtime_deploy_job_reading.recover_broker_pending``, reached through ``check_pin``).
``deploy/deploy-agent-dev-broker-recover.service`` writes it. The action restarts the dev
broker container and waits for its docker health. A prod or stability broker is refused
with a typed error before any docker call. The bounds are the contract's ``settings``.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

#: The file whose presence in the state directory asks for one recovery. Its content is
#: empty (dev) or ``{"lane": "<lane>"}``; any lane but dev is refused.
BROKER_RECOVER_TRIGGER = "broker-recover.trigger"
#: One JSON record per trigger handled, under the state directory.
BROKER_RECOVER_RECORD_DIR = "broker-recover"

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class BrokerRecoverRefusedError(Exception):
    """The lane's broker is not one this action may restart."""

    def __init__(self, lane: str) -> None:
        self.lane = lane
        super().__init__(
            f"broker-recover refuses the {lane!r} broker: only the dev broker is restarted"
        )


class BrokerRecoverUnhealthyError(Exception):
    """The restarted broker did not read healthy within the bound."""

    def __init__(self, container: str, last_health: str, waited: float) -> None:
        self.container = container
        self.last_health = last_health
        super().__init__(f"{container} read {last_health!r} after {waited:.0f}s")


class ModelBrokerRecoverSettings(BaseModel):
    """The contract's ``broker_recover_*`` settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    health_timeout_seconds: float
    health_poll_seconds: float
    docker_timeout_seconds: int


class ModelBrokerRecoverResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    lane: str
    container: str
    health: str
    outcome: str
    detail: str = ""


def _default_run(argv: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv, capture_output=True, text=True, check=False, timeout=timeout
    )


def recover_broker(
    lane: str,
    *,
    dev_container: str,
    settings: ModelBrokerRecoverSettings,
    run: Runner = _default_run,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> ModelBrokerRecoverResult:
    """Restart the dev broker ``dev_container`` and wait for its docker health."""
    if lane != "dev":
        raise BrokerRecoverRefusedError(lane)
    restart = run(["docker", "restart", dev_container], settings.docker_timeout_seconds)
    if restart.returncode != 0:
        raise BrokerRecoverUnhealthyError(
            dev_container, f"restart-failed:rc={restart.returncode}", 0.0
        )
    started = clock()
    while True:
        probe = run(
            [
                "docker",
                "inspect",
                "--format",
                "{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}",
                dev_container,
            ],
            settings.docker_timeout_seconds,
        )
        health = probe.stdout.strip() if probe.returncode == 0 else "absent"
        if health == "healthy":
            return ModelBrokerRecoverResult(
                lane=lane,
                container=dev_container,
                health=health,
                outcome="recovered",
            )
        waited = clock() - started
        if waited >= settings.health_timeout_seconds:
            raise BrokerRecoverUnhealthyError(dev_container, health, waited)
        sleep(settings.health_poll_seconds)


def consume_trigger(state_dir: Path) -> str | None:
    """Remove the trigger file and return the lane it names (``dev`` when empty), or None."""
    path = Path(state_dir) / BROKER_RECOVER_TRIGGER
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8").strip()
    path.unlink()
    return str(json.loads(text)["lane"]) if text else "dev"


def run_pending_recover(
    state_dir: Path,
    *,
    dev_container: str,
    settings: ModelBrokerRecoverSettings,
    now: datetime,
    run: Runner = _default_run,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> ModelBrokerRecoverResult | None:
    """Run the recovery a trigger asks for and write its record; None when no trigger."""
    try:
        lane = consume_trigger(state_dir)
    except (ValueError, KeyError, TypeError) as exc:
        lane = None
        result = ModelBrokerRecoverResult(
            lane="",
            container="",
            health="",
            outcome="refused",
            detail=f"unreadable trigger: {type(exc).__name__}",
        )
    else:
        if lane is None:
            return None
        try:
            result = recover_broker(
                lane,
                dev_container=dev_container,
                settings=settings,
                run=run,
                sleep=sleep,
                clock=clock,
            )
        except BrokerRecoverRefusedError as exc:
            result = ModelBrokerRecoverResult(
                lane=lane, container="", health="", outcome="refused", detail=str(exc)
            )
        except BrokerRecoverUnhealthyError as exc:
            result = ModelBrokerRecoverResult(
                lane=lane,
                container=exc.container,
                health=exc.last_health,
                outcome="unhealthy",
                detail=str(exc),
            )
    record_dir = Path(state_dir) / BROKER_RECOVER_RECORD_DIR
    record_dir.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
    (record_dir / f"{stamp}.json").write_text(
        json.dumps(
            {**result.model_dump(mode="json"), "at": now.isoformat()}, sort_keys=True
        ),
        encoding="utf-8",
    )
    return result
