# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-21110: ``onex skill context_pack`` publishes to a deployed lane and hosts nothing.

The command is published as an enveloped ``ModelContextPackCommand`` on the node
contract's command topic, the reply is awaited by the command's correlation id, and
no node handler is imported or run in the CLI process. With no consumer bound the
run is refused before anything is published.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import pytest
from click.testing import CliRunner, Result
from pydantic import BaseModel, ConfigDict

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.cli import cli_skill, delegate_locus
from omnibase_infra.cli.cli_skill import load_skill_registry, run_skill_by_name
from omnibase_infra.cli.model_skill_terminal_publish_target import (
    ModelSkillTerminalPublishTarget,
)
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.handlers import skill_remote_dispatch
from omnibase_infra.handlers.skill_remote_runtime import SkillRemoteRequestRuntime

pytestmark = pytest.mark.unit

_COMMAND = "onex.cmd.omniintelligence.context-pack-requested.v1"
_BUILT = "onex.cmd.omniintelligence.context-pack-built.v1"
_FAILED = "onex.cmd.omniintelligence.context-pack-failed.v1"
_HANDLER_MODULE = "omn21110_handler_that_must_not_be_imported"


class ModelFakeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile_name: str
    session_id: str | None = None
    caller_scope: dict[str, str] = {}


class ModelFakeCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request: ModelFakeRequest
    access: dict[str, str]


def _contract(tmp_path: Path) -> Path:
    path = tmp_path / "contract.yaml"
    path.write_text(
        f"""
name: node_context_pack_orchestrator
input_model: {{name: ModelFakeCommand, module: {__name__}}}
handler_routing:
  routing_strategy: payload_type_match
  handlers:
    - handler: {{name: H, module: {_HANDLER_MODULE}}}
      event_model: {{name: ModelFakeCommand, module: {__name__}}}
event_bus:
  subscribe_topics: [{_COMMAND}]
  publish_topics: [{_BUILT}, {_FAILED}]
terminal_event: {_BUILT}
runtime_dispatch:
  command_topic: {_COMMAND}
  terminal_events: {{success: {_BUILT}, failure: {_FAILED}}}
""",
        encoding="utf-8",
    )
    return path


def _lane_bus(
    reply_topic: str, reply: dict[str, object], seen: list[dict[str, object]]
) -> Callable[[object], EventBusInmemory]:
    """A bus with a stand-in lane consumer that answers the command."""

    class LaneBus(EventBusInmemory):
        async def start(self) -> None:
            await super().start()

            async def answer(message: ModelEventMessage) -> None:
                wire = json.loads(message.value)
                seen.append(wire)
                envelope = ModelEventEnvelope[dict[str, object]](
                    payload=reply, correlation_id=wire["correlation_id"]
                )
                await self.publish(
                    reply_topic, None, envelope.model_dump_json().encode()
                )

            await self.subscribe(_COMMAND, on_message=answer, group_id="lane")

    bus = LaneBus(environment="test", group="test")
    return lambda _runtime: bus


@pytest.fixture(autouse=True)
def _wiring(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    load_skill_registry.cache_clear()
    monkeypatch.setenv("ONEX_ARTIFACT_STORE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("ONEX_TENANT_ID", "lab-tenant")
    monkeypatch.setattr(cli_skill, "check_omnimarket_drift", lambda **_: None)
    contract = _contract(tmp_path)
    monkeypatch.setattr(cli_skill, "_resolve_packaged_contract", lambda _n: contract)
    monkeypatch.setattr(
        skill_remote_dispatch,
        "_lane_target",
        lambda lane, _root: ModelSkillTerminalPublishTarget(
            lane=lane, bootstrap_servers="broker.invalid:9092", transport=None
        ),
    )
    monkeypatch.setattr(delegate_locus, "_sleep", lambda _s: None)


def _bind_consumer(monkeypatch: pytest.MonkeyPatch, groups: tuple[str, ...]) -> None:
    monkeypatch.setattr(delegate_locus, "live_consumer_groups", lambda **_: groups)


def _invoke(tmp_path: Path, *args: str) -> Result:
    return CliRunner().invoke(
        run_skill_by_name,
        [
            "context_pack",
            "--state-root",
            str(tmp_path / "state"),
            "--emit-socket",
            str(tmp_path / "none.sock"),
            *args,
        ],
    )


def _receipt(result: Result) -> dict[str, object]:
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_the_command_is_published_to_the_lane_and_nothing_is_hosted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[dict[str, object]] = []
    candidate = str(uuid4())
    reply = {"status": "ok", "profile_name": "lane_brief", "candidate_id": candidate}
    _bind_consumer(monkeypatch, ("dev.node_context_pack_orchestrator",))
    monkeypatch.setattr(
        SkillRemoteRequestRuntime,
        "_create_event_bus",
        _lane_bus(_BUILT, reply, seen),
    )

    result = _invoke(
        tmp_path, "--profile", "lane_brief", "--caller-scope", '{"lane": "x"}'
    )

    assert result.exit_code == 0, result.output
    receipt = _receipt(result)
    assert receipt["status"] == "success"
    body = receipt["result"]
    assert body["candidate_id"] == candidate
    assert body["dispatch"]["handler_locus"] == "dispatched"
    assert body["dispatch"]["command_topic"] == _COMMAND
    (wire,) = seen
    assert wire["tenant_id"] == "lab-tenant"
    assert wire["payload"] == {
        "request": {
            "profile_name": "lane_brief",
            "session_id": None,
            "caller_scope": {"lane": "x"},
        },
        "access": {"tenant_id": "lab-tenant"},
    }
    assert _HANDLER_MODULE not in sys.modules


def test_a_failed_build_is_a_failed_receipt_carrying_its_class(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reply = {"status": "failed", "failure_class": "required_factor_missing"}
    _bind_consumer(monkeypatch, ("dev.node_context_pack_orchestrator",))
    monkeypatch.setattr(
        SkillRemoteRequestRuntime,
        "_create_event_bus",
        _lane_bus(_FAILED, reply, []),
    )

    result = _invoke(tmp_path, "--profile", "lane_brief")

    assert result.exit_code == 1, result.output
    receipt = _receipt(result)
    assert receipt["status"] == "failed"
    summary = receipt["result"]
    assert summary["handler_result"]["failure_class"] == "required_factor_missing"
    assert summary["handler_locus"] == "dispatched"


def test_no_consumer_is_refused_before_anything_is_published(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[dict[str, object]] = []
    _bind_consumer(monkeypatch, ())
    monkeypatch.setattr(
        SkillRemoteRequestRuntime,
        "_create_event_bus",
        _lane_bus(_BUILT, {"status": "ok"}, seen),
    )

    result = _invoke(tmp_path, "--profile", "lane_brief", "--timeout", "2")

    assert result.exit_code != 0
    assert "no live consumer group is bound" in result.output
    assert seen == []
    assert _HANDLER_MODULE not in sys.modules
