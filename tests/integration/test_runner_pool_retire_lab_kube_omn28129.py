# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The pool that declares ``lab-kube`` stays retirable through its node (OMN-28129).

The class is a fact about a CI pool, not another kind of pool. The retire verb
takes a pool only when every one of its classes is a CI class, so a new class
it does not know would make the pool impossible to retire. This boots the node
from its real contract and asks for a dry run of the pool the shipped fleet
declaration marks.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.models.model_runner_pool_retire_request import (
    ModelRunnerPoolRetireRequest,
)
from omnibase_infra.models.model_runner_pool_retire_result import (
    ModelRunnerPoolRetireResult,
)
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]
FLEET = ROOT / "config/runner_fleet.yaml"
CONTRACT = ROOT / "src/omnibase_infra/nodes/node_runner_pool_retire/contract.yaml"


def _lab_kube_pool() -> tuple[str, str]:
    """``(host, prefix)`` of the one declared pool with the class, read from the fleet."""
    fleet = load_runner_fleet_config(FLEET)
    (found,) = [
        (host.host, row.runner_name_prefix)
        for host in fleet.hosts
        for row in (host, *host.pools)
        if "lab-kube" in row.classes
    ]
    return found


@pytest.mark.asyncio
async def test_dry_run_plans_the_runners_of_the_lab_kube_pool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    host, prefix = _lab_kube_pool()
    log = tmp_path / "ssh.log"
    ssh = tmp_path / "ssh"
    ssh.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$*\" >> '{log}'\n"
        'case "$*" in\n'
        f'  *"docker ps -a"*) echo "cid1 {prefix}-1 running {prefix} {prefix}-1" ;;\n'
        '  *"docker logs"*) echo idle ;;\n'
        "esac\nexit 0\n"
    )
    ssh.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")

    manifest = discover_contracts_from_paths([CONTRACT])
    assert manifest.errors == ()
    declaration = manifest.contracts[0]
    assert declaration.event_bus is not None
    (command_topic,) = declaration.event_bus.subscribe_topics
    (terminal_topic,) = declaration.event_bus.publish_topics
    correlation = uuid4()
    result_future: asyncio.Future[ModelRunnerPoolRetireResult] = (
        asyncio.get_running_loop().create_future()
    )

    async def collect(message: ModelEventMessage) -> None:
        envelope = ModelEventEnvelope[object].model_validate_json(message.value)
        if envelope.correlation_id == correlation and not result_future.done():
            result_future.set_result(
                ModelRunnerPoolRetireResult.model_validate(envelope.payload)
            )

    bus = EventBusInmemory(environment="dev", group=str(uuid4()))
    await bus.start()
    try:
        await bus.subscribe(terminal_topic, group_id=str(uuid4()), on_message=collect)
        engine = MessageDispatchEngine()
        await wire_from_manifest(manifest, engine, event_bus=bus, environment="dev")
        engine.freeze()
        request = ModelRunnerPoolRetireRequest(
            host=host, prefix=prefix, fleet_config=FLEET, dry_run=True
        )
        envelope = ModelEventEnvelope[dict[str, object]](
            correlation_id=correlation,
            event_type=request.operation,
            payload=request.model_dump(mode="json"),
        )
        await bus.publish(
            command_topic, None, envelope.model_dump_json().encode(), None
        )
        result = await asyncio.wait_for(result_future, timeout=30)
    finally:
        await bus.close()

    assert result.success is True, result.error_message
    assert result.planned == (f"{prefix}-1",)
    assert result.busy == ()
    log_text = log.read_text()
    assert "docker stop" not in log_text
    assert "docker rm" not in log_text
