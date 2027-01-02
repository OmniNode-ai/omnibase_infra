# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The owning runtime process for the OMN-18296 restart-mid-delegation case.

Started by ``test_omn18296_restart_mid_delegation.py`` as a child process that
the parent SIGKILLs and starts again. It does what the kernel does: a real
``EventBusKafka``, ``wire_from_manifest`` over a ``state_io`` contract read from
disk, then it runs until killed. The handler and codec stand in for the
delegation orchestrator: the request leg persists ``ROUTED``/``in_flight`` and
publishes an inference command; the response leg completes a workflow that is
not already terminal, exactly as the orchestrator's own FSM guard does.

It prints one line per event so the parent can sequence the kill:
``ready``, ``request=<cid>`` and ``response=<cid>``.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.event_bus.topic_constants import (
    derive_event_type_alias_for_topic,
)
from omnibase_infra.models import model_db_connection_limit
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest
from omnibase_infra.runtime.auto_wiring.models.model_auto_wiring_manifest import (
    ModelAutoWiringManifest,
)
from omnibase_infra.runtime.auto_wiring.models.model_contract_version import (
    ModelContractVersion,
)
from omnibase_infra.runtime.auto_wiring.models.model_discovered_contract import (
    ModelDiscoveredContract,
)
from omnibase_infra.runtime.auto_wiring.models.model_event_bus_wiring import (
    ModelEventBusWiring,
)
from omnibase_infra.runtime.auto_wiring.models.model_handler_ref import ModelHandlerRef
from omnibase_infra.runtime.auto_wiring.models.model_handler_routing import (
    ModelHandlerRouting,
)
from omnibase_infra.runtime.auto_wiring.models.model_handler_routing_entry import (
    ModelHandlerRoutingEntry,
)
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine
from omnibase_infra.runtime.state_io.state_store_adapter import (
    CONTEXTVAR_STATE_IO_ROWS,
)

TERMINAL_STATES = ("COMPLETED", "FAILED")
MODULE = "tests.integration.event_bus.omn18296_restart_runtime"
_pending_state: dict[str, str] = {}


class ModelRestartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    correlation_id: UUID
    tenant_id: str
    prompt: str


class ModelRestartInferenceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    correlation_id: UUID
    content: str


class ModelInferenceRequested(BaseModel):
    model_config = ConfigDict(extra="forbid")

    correlation_id: UUID


class ModelDelegationCompleted(BaseModel):
    model_config = ConfigDict(extra="forbid")

    correlation_id: UUID
    tenant_id: str | None = None
    causation_id: UUID | None = None


class ModelDelegationFailed(BaseModel):
    model_config = ConfigDict(extra="forbid")

    correlation_id: UUID
    tenant_id: str | None = None
    causation_id: UUID | None = None
    failure_reason: str = ""
    terminal_failure_reason: str | None = None


class HandlerRestartWorkflow:
    """Both legs of a two-leg workflow, one handler class as in delegation."""

    async def handle(self, request: BaseModel) -> BaseModel | None:
        cid = str(request.correlation_id)
        rows = CONTEXTVAR_STATE_IO_ROWS.get() or {}
        current = rows.get(cid, (None, 0))[0]
        if isinstance(request, ModelRestartRequest):
            print(f"request={cid}", flush=True)
            if current is not None:
                return None
            _pending_state[cid] = json.dumps(
                {"tenant_id": request.tenant_id, "state": "ROUTED", "in_flight": True}
            )
            return ModelInferenceRequested(correlation_id=request.correlation_id)
        print(f"response={cid}", flush=True)
        if current is None:
            return None
        row = json.loads(current)
        if row["state"] in TERMINAL_STATES:
            return None
        _pending_state[cid] = json.dumps(
            {**row, "state": "COMPLETED", "in_flight": False}
        )
        return ModelDelegationCompleted(correlation_id=UUID(cid))


class HandlerRestartRequest(HandlerRestartWorkflow):
    """The request leg's routing entry (dispatcher ids are per handler name)."""


class HandlerRestartResponse(HandlerRestartWorkflow):
    """The response leg's routing entry."""


class CodecRestartWorkflow:
    def flush(self, cid: str) -> str | None:
        return _pending_state.pop(cid, None)

    def build_abandoned_terminal(
        self,
        *,
        correlation_id: str,
        tenant_id: str,
        state: str,
        payload_json: str,
        failure_class: str,
        failure_code: str | None,
        max_wall_seconds: int,
    ) -> tuple[str, str, dict[str, object]]:
        camel = "".join(part.capitalize() for part in failure_class.split("_"))
        return (
            MODULE,
            "ModelDelegationFailed",
            {
                "correlation_id": correlation_id,
                "tenant_id": tenant_id,
                "failure_reason": (
                    f"abandoned in {state} past the {max_wall_seconds}s bound"
                ),
                "terminal_failure_reason": f"{camel}Error: {failure_code}",
            },
        )


class _StoredStateIoLimit:
    """The state_io limit a settings store would hold for this runtime (OMN-19415).

    The suite's stand-in is a fixture of the parent process and does not reach
    this child, whose state_io pool refuses to open without a stored limit.
    """

    async def read_current(self, overlay_id: str) -> dict[str, object]:
        return {"document": {"state_io": {"max_connections": 5}}}


def _entry(handler: str, event_model: str, topic: str) -> ModelHandlerRoutingEntry:
    return ModelHandlerRoutingEntry(
        handler=ModelHandlerRef(name=handler, module=MODULE),
        event_model=ModelHandlerRef(name=event_model, module=MODULE),
        event_type=derive_event_type_alias_for_topic(topic),
    )


async def main(
    bootstrap: str, contract_path: Path, environment: str, *topics: str
) -> None:
    model_db_connection_limit._open_store = (
        lambda environ, overlay_id: _StoredStateIoLimit()
    )
    bus = EventBusKafka(
        config=ModelKafkaEventBusConfig(
            bootstrap_servers=bootstrap,
            environment="local",
            timeout_seconds=30,
            auto_offset_reset="earliest",
        )
    )
    await bus.start()
    engine = MessageDispatchEngine()
    await wire_from_manifest(
        ModelAutoWiringManifest(
            contracts=(
                ModelDiscoveredContract(
                    name="node_restart_workflow_orchestrator",
                    node_type="ORCHESTRATOR_GENERIC",
                    contract_version=ModelContractVersion(major=1, minor=0, patch=0),
                    contract_path=contract_path,
                    entry_point_name="node_restart_workflow_orchestrator",
                    package_name="omnibase_infra",
                    event_bus=ModelEventBusWiring(
                        subscribe_topics=topics, publish_topics=()
                    ),
                    handler_routing=ModelHandlerRouting(
                        routing_strategy="payload_type_match",
                        handlers=(
                            _entry(
                                "HandlerRestartRequest",
                                "ModelRestartRequest",
                                topics[0],
                            ),
                            _entry(
                                "HandlerRestartResponse",
                                "ModelRestartInferenceResponse",
                                topics[1],
                            ),
                        ),
                    ),
                ),
            )
        ),
        engine,
        event_bus=bus,
        environment=environment,
    )
    engine.freeze()
    print("ready", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    # Imported under its package name so the wiring resolves the same classes
    # this process runs, not a second ``__main__`` copy of them.
    runtime = importlib.import_module(MODULE)
    asyncio.run(
        runtime.main(sys.argv[1], Path(sys.argv[2]), sys.argv[3], *sys.argv[4:])
    )
