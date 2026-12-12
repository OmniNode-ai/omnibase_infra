# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A malformed-command terminal answers a command once and is never answered itself.

A contract's declared failure topic is a command's answer. Binding every
subscribe topic to it also bound the contract's EVENT subscriptions, and a
failure topic that another contract subscribes to as an event delivered the
typed terminal to a consumer whose event model refused it. That refusal was a
publisher_malformed refusal of its own, answered with another terminal, so one
refused command fed itself back through the failure topic (about 3160 refusals
in 20 minutes on a dev boot, OMN-27442).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import yaml

from omnibase_core.models.dispatch.model_dispatch_route import ModelDispatchRoute
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.enums.enum_dispatch_status import EnumDispatchStatus
from omnibase_infra.enums.enum_message_category import EnumMessageCategory
from omnibase_infra.models.dispatch.model_dispatch_refusal import (
    bind_contract_failure_terminal,
)
from omnibase_infra.models.dispatch.model_malformed_command_terminal import (
    ModelMalformedCommandTerminal,
)
from omnibase_infra.runtime.contract_terminal_events import (
    declared_failure_terminal_topics,
)
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

_COMMAND = "onex.cmd.test-service.do-thing.v1"
_EVENT = "onex.evt.test-service.thing-observed.v1"
_FAILURE = "onex.evt.test-service.do-thing-failed.v1"
_COMPLETED = "onex.evt.test-service.do-thing-completed.v1"
_CONTRACT = f"""
name: node_test_service_orchestrator
version: 1.0.0
node_type: orchestrator
runtime_dispatch:
  terminal_events:
    success: {_COMPLETED}
    failure: {_FAILURE}
event_bus:
  version: {{major: 1, minor: 0, patch: 0}}
  subscribe_topics:
    - {_COMMAND}
    - {_EVENT}
    - {_FAILURE}
  publish_topics:
    - {_COMPLETED}
    - {_FAILURE}
terminal_event: {_COMPLETED}
""".strip()


def _requires_prompt(payload: object) -> bool:
    return isinstance(payload, dict) and "prompt" in payload


def _bound_topics(tmp_path: Path) -> dict[str, str]:
    path = tmp_path / "contract.yaml"
    path.write_text(_CONTRACT, encoding="utf-8")
    declared = yaml.safe_load(_CONTRACT)["event_bus"]
    contract = SimpleNamespace(
        contract_path=path,
        terminal_event=yaml.safe_load(_CONTRACT)["terminal_event"],
        event_bus=SimpleNamespace(
            subscribe_topics=tuple(declared["subscribe_topics"]),
            publish_topics=tuple(declared["publish_topics"]),
        ),
    )
    engine = MessageDispatchEngine()
    bind_contract_failure_terminal(
        engine,
        contract,
        declared_failure_terminal_topics(
            path,
            success_topic=contract.terminal_event,
            publishable_topics=contract.event_bus.publish_topics,
        ),
    )
    return dict(engine.failure_terminals._topics)


@pytest.mark.unit
def test_only_command_topics_are_bound_to_the_failure_topic(tmp_path: Path) -> None:
    # An event notification has no caller holding a correlation open, so a
    # refused event is never answered on the contract's failure topic.
    assert _bound_topics(tmp_path) == {_COMMAND: _FAILURE}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a_malformed_terminal_arriving_as_a_command_is_not_answered() -> None:
    engine = MessageDispatchEngine()

    async def handler(envelope: ModelEventEnvelope[object]) -> None:
        return None

    engine.register_dispatcher(
        dispatcher_id="d1",
        dispatcher=handler,
        category=EnumMessageCategory.COMMAND,
        message_types={"test-service.do-thing"},
        payload_type_matcher=_requires_prompt,
    )
    engine.register_route(
        ModelDispatchRoute(
            route_id="r1",
            topic_pattern=_COMMAND,
            message_category=EnumMessageCategory.COMMAND,
            dispatcher_id="d1",
        )
    )
    engine.failure_terminals.bind(command_topic=_COMMAND, failure_topic=_FAILURE)
    engine.freeze()
    terminal = ModelMalformedCommandTerminal(
        topic=_FAILURE,
        correlation_id=uuid4(),
        failure_reason="payload failed validation",
        origin_topic=_COMMAND,
    )
    envelope = ModelEventEnvelope(
        payload=terminal.model_dump(mode="json"),
        correlation_id=terminal.correlation_id,
        event_type="test-service.do-thing",
    )

    result = await engine.dispatch(_COMMAND, envelope)

    assert result.status == EnumDispatchStatus.NO_DISPATCHER
    assert result.dlq_topic
    assert result.output_events == []
