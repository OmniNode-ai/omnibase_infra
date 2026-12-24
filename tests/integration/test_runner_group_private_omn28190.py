# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28190: node_deploy_runners, booted from its contract, judges the runner group.

The node, its handler and a real pool Compose file run; ssh and gh are stand-ins
on PATH, so no host is reached and no live group is read.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

import pytest

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.models.model_deploy_runners_request import ModelDeployRunnersRequest
from omnibase_infra.models.model_deploy_runners_result import ModelDeployRunnersResult
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "src/omnibase_infra/nodes/node_deploy_runners/contract.yaml"
COMPOSE = ROOT / "docker/docker-compose.runners-hp053-ci-mq-runner.yml"

# Answers `docker compose config --format json` for the group lines sent on stdin.
_SSH = """import json, sys
sys.stdin.read()
env = dict([("RUNNER_" + "TOKEN", "preflight"), ("RUNNER_GROUP", "fake-group")])
print(json.dumps({"services": {"r-1": {"environment": env}}}))
"""

_GH = """import json, os, sys
case = os.environ["RUNNER_TEST_GROUP"]
if case == "unreadable":
    sys.exit(1)
name = "another-group" if case == "missing" else "fake-group"
print(json.dumps([{"runner_groups": [
    {"name": name, "allows_public_repositories": case == "public"}]}]))
"""


async def _dispatch(request: ModelDeployRunnersRequest) -> ModelDeployRunnersResult:
    manifest = discover_contracts_from_paths([CONTRACT])
    assert manifest.errors == ()
    declaration = manifest.contracts[0]
    assert declaration.event_bus is not None
    (command_topic,) = declaration.event_bus.subscribe_topics
    (terminal_topic,) = declaration.event_bus.publish_topics
    correlation = uuid4()
    result_future: asyncio.Future[ModelDeployRunnersResult] = (
        asyncio.get_running_loop().create_future()
    )

    async def collect(message: ModelEventMessage) -> None:
        envelope = ModelEventEnvelope[object].model_validate_json(message.value)
        if envelope.correlation_id == correlation and not result_future.done():
            result_future.set_result(
                ModelDeployRunnersResult.model_validate(envelope.payload)
            )

    bus = EventBusInmemory(environment="dev", group=str(uuid4()))
    await bus.start()
    try:
        await bus.subscribe(terminal_topic, group_id=str(uuid4()), on_message=collect)
        engine = MessageDispatchEngine()
        await wire_from_manifest(manifest, engine, event_bus=bus, environment="dev")
        engine.freeze()
        envelope = ModelEventEnvelope[dict[str, object]](
            correlation_id=correlation,
            event_type=request.operation,
            payload=request.model_dump(mode="json"),
        )
        await bus.publish(
            command_topic, None, envelope.model_dump_json().encode(), None
        )
        return await asyncio.wait_for(result_future, timeout=60)
    finally:
        await bus.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "refusal"),
    [
        ("public", "RUNNER-GROUP-PUBLIC"),
        ("missing", "RUNNER-GROUP-MISSING"),
        ("unreadable", "RUNNER-GROUP-UNREAD"),
        ("private", ""),
    ],
)
async def test_booted_node_judges_runner_group(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str, refusal: str
) -> None:
    for name, body in (("ssh", _SSH), ("gh", _GH)):
        program = tmp_path / name
        program.write_text(f"#!{sys.executable}\n{body}")
        program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("RUNNER_TEST_GROUP", case)

    result = await _dispatch(
        ModelDeployRunnersRequest(
            host="stand-in-host",
            host_dir=str(tmp_path),
            compose_file=str(COMPOSE),
            prefix="hp053-ci-mq-runner",
            count=1,
            secondary=False,
            group_check=True,
            org="FakeOrg",
        )
    )

    assert result.success is (not refusal)
    assert refusal in (result.error_message or "")
