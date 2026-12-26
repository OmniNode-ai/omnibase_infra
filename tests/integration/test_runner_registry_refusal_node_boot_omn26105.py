# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Boot both runner nodes from their real contracts and refuse the registry read (OMN-26105)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_image_roll_result import (
    ModelRunnerImageRollResult,
)
from omnibase_infra.models.model_runner_pool_retire_request import (
    ModelRunnerPoolRetireRequest,
)
from omnibase_infra.models.model_runner_pool_retire_result import (
    ModelRunnerPoolRetireResult,
)
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]
FLEET = ROOT / "config/runner_fleet.yaml"
# Assembled at run time so no token-shaped literal sits in the tree.
PAT = "ghp" + "_" + "A1b2C3d4E5" * 3 + "F6g7H8"
STDOUT_BODY = '{"message": "stdout body never shown"}'


def _install_stubs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "gh-stderr.txt").write_text(
        f"gh: rejected token {PAT}\nsecond line never shown\n"
    )
    (tmp_path / "gh-stdout.txt").write_text(STDOUT_BODY + "\n")
    gh = tmp_path / "gh"
    gh.write_text(
        f"#!/bin/sh\ncat '{tmp_path}/gh-stdout.txt'\n"
        f"cat '{tmp_path}/gh-stderr.txt' >&2\nexit 1\n"
    )
    gh.chmod(0o700)
    log = tmp_path / "ssh.log"
    ssh = tmp_path / "ssh"
    ssh.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$*\" >> '{log}'\n"
        'case "$*" in\n'
        "  *onex-cached-credentials-probe*) echo cached ;;\n"
        '  *"docker ps -a"*) echo "cid1 hp053-ci-runner-1 running hp053-ci-runner hp053-ci-runner-1" ;;\n'
        '  *"docker logs"*) echo idle ;;\n'
        "esac\nexit 0\n"
    )
    ssh.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    return log


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("node", "expected_prefix"),
    [
        (
            "node_runner_pool_retire",
            "hp053-ci-runner-1: Could not read the organization runner registry (gh exit 1): ",
        ),
        (
            "node_runner_image_roll",
            "Could not read the organization runner registry (gh exit 1): ",
        ),
    ],
    ids=["pool_retire", "image_roll"],
)
async def test_registry_refusal_is_reported_without_secrets_or_host_writes(
    node: str,
    expected_prefix: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ssh_log = _install_stubs(tmp_path, monkeypatch)
    contract = ROOT / f"src/omnibase_infra/nodes/{node}/contract.yaml"
    manifest = discover_contracts_from_paths([contract])
    assert manifest.errors == ()
    declaration = manifest.contracts[0]
    assert declaration.event_bus is not None
    (command_topic,) = declaration.event_bus.subscribe_topics
    (terminal_topic,) = declaration.event_bus.publish_topics
    correlation = uuid4()
    result_future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
    result_model: Any = (
        ModelRunnerPoolRetireResult
        if node == "node_runner_pool_retire"
        else ModelRunnerImageRollResult
    )

    async def collect(message: ModelEventMessage) -> None:
        envelope = ModelEventEnvelope[object].model_validate_json(message.value)
        if envelope.correlation_id == correlation and not result_future.done():
            result_future.set_result(result_model.model_validate(envelope.payload))

    bus = EventBusInmemory(environment="dev", group=str(uuid4()))
    await bus.start()
    try:
        await bus.subscribe(terminal_topic, group_id=str(uuid4()), on_message=collect)
        engine = MessageDispatchEngine()
        await wire_from_manifest(manifest, engine, event_bus=bus, environment="dev")
        engine.freeze()
        if node == "node_runner_pool_retire":
            request: Any = ModelRunnerPoolRetireRequest(
                host="h053",
                prefix="hp053-ci-runner",
                fleet_config=FLEET,
                limit=1,
                dry_run=False,
            )
        else:
            request = ModelRunnerImageRollRequest(
                host="h053",
                prefix="hp053-ci-runner",
                repo_root=ROOT,
                fleet_config=FLEET,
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
    assert result.success is False
    assert result.error_message is not None
    assert result.error_message.startswith(expected_prefix)
    assert "<redacted>" in result.error_message
    assert PAT not in result.error_message
    assert "second line never shown" not in result.error_message
    assert STDOUT_BODY not in result.error_message
    assert "stdout body never shown" not in result.error_message
    log_text = ssh_log.read_text() if ssh_log.exists() else ""
    assert "docker rm" not in log_text
    assert "docker stop" not in log_text
