# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deployed dispatch port types its option refusals (OMN-18925).

The delegate handler reports ``dispatch_option_unsupported`` only for the
consumer's ``DispatchOptionRefusedError``. The consumer sits above this repo and
is not installed here, so a module of the same dotted name stands in for it.
"""

from __future__ import annotations

import sys
import types
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import BaseModel

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.models.model_event_message import ModelEventMessage
from omnibase_infra.handlers.handler_delegation_dispatch_port import (
    RuntimeDelegationDispatchPort,
)
from omnibase_infra.handlers.handler_delegation_dispatch_terminal import (
    HandlerDelegationDispatchTerminal,
)
from omnibase_infra.models.delegation.model_delegation_dispatch_port_request import (
    ModelDelegationDispatchPortRequest,
)
from omnibase_infra.runtime.runtime_local_ingress import ModelRuntimeLocalIngressRoute

pytestmark = pytest.mark.integration

_REFUSAL_MODULE = (
    "omnimarket.nodes.node_delegate_skill_orchestrator.ports."
    "port_runtime_delegation_dispatch"
)

_ROUTE = ModelRuntimeLocalIngressRoute(
    node_name="node_delegation_orchestrator",
    contract_name="node_delegation_orchestrator",
    command_topic="onex.cmd.omnimarket.delegation-request.v1",
    event_type="omnimarket.delegation-request",
    terminal_event="onex.evt.omnimarket.delegation-completed.v1",
    terminal_events=(
        "onex.evt.omnimarket.delegation-completed.v1",
        "onex.evt.omnimarket.delegation-failed.v1",
    ),
    contract_path="/contracts/omnimarket/node_delegation_orchestrator/contract.yaml",
    package_name="omnimarket",
)


class _StubRefusedError(ValueError):
    refusal_code = "dispatch_option_unsupported"


class _NamedTestFile(BaseModel):
    path: str
    content: str


class _NamedTestSpec(BaseModel):
    workspace_root: str | None = None
    answer_path: str = "answer.py"
    test_ids: tuple[str, ...] = ("test_answer.py::test_adds",)
    test_files: tuple[_NamedTestFile, ...] = ()


@pytest.fixture(autouse=True)
def _consumer_refusal_class(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType(_REFUSAL_MODULE)
    module.__dict__["DispatchOptionRefusedError"] = _StubRefusedError
    monkeypatch.setitem(sys.modules, _REFUSAL_MODULE, module)


async def _dispatch(**options: object) -> list[bytes]:
    """Dispatch through the real port and return what reached the command topic."""
    bus = EventBusInmemory(environment="test", group="uncarried-option")
    await bus.start()
    published: list[bytes] = []

    async def consumer(message: ModelEventMessage) -> None:
        published.append(message.value)
        command = ModelEventEnvelope[dict[str, object]].model_validate_json(
            message.value
        )
        terminal = ModelEventEnvelope[dict[str, object]](
            payload={"content": "runtime-ok", "quality_passed": True},
            correlation_id=command.correlation_id,
            envelope_timestamp=datetime.now(UTC),
            event_type=_ROUTE.terminal_events[0],
            source_tool="node_delegation_orchestrator",
        )
        await bus.publish(
            _ROUTE.terminal_events[0], None, terminal.model_dump_json().encode(), None
        )

    unsubscribe = await bus.subscribe(
        _ROUTE.command_topic, group_id="uncarried-option", on_message=consumer
    )
    port = RuntimeDelegationDispatchPort(
        event_bus=bus,
        routes={"delegation.orchestrate": _ROUTE},
        terminal=HandlerDelegationDispatchTerminal(),
    )
    try:
        request: dict[str, object] = {
            "prompt": "Write add.",
            "task_type": "code_generation",
            "correlation_id": uuid4(),
            "max_tokens": None,
            "source_file_path": None,
            "source_session_id": None,
            "wait": True,
            "execution_timeout_seconds": 5,
            "terminal_delivery_margin_seconds": 1,
            **options,
        }
        await port.handle(ModelDelegationDispatchPortRequest.model_validate(request))
    except _StubRefusedError:
        assert published == []
        raise
    finally:
        await unsubscribe()
        await bus.close()
    return published


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"model": "requested-model"},
        {"probe_ladder": object()},
        {
            "named_tests": _NamedTestSpec(
                workspace_root="/consumer-workspace",
                test_files=(_NamedTestFile(path="t.py", content="x"),),
            )
        },
        {"named_tests": _NamedTestSpec()},
    ],
    ids=["model", "probe-ladder", "workspace-path", "no-inline-files"],
)
async def test_deployed_port_refuses_uncarried_option(
    options: dict[str, object],
) -> None:
    with pytest.raises(_StubRefusedError) as refusal:
        await _dispatch(**options)

    assert refusal.value.refusal_code == "dispatch_option_unsupported"


@pytest.mark.asyncio
async def test_a_run_with_no_refused_option_is_published_once() -> None:
    assert len(await _dispatch()) == 1
