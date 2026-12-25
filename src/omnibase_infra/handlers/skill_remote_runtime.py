# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime that publishes a skill command to a lane and awaits it (OMN-21110)."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import cast

from pydantic import JsonValue

from omnibase_core.enums.enum_workflow_result import EnumWorkflowResult
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_core.models.runtime.model_contract_terminal_topic import (
    ModelContractTerminalTopic,
)
from omnibase_core.protocols.runtime.protocol_local_runtime_bus import (
    ProtocolLocalRuntimeBus,
)
from omnibase_core.runtime.contract_terminal_topics import resolve_terminal_topics
from omnibase_infra.cli.receipt_mode import ExecutionGraphHostingRuntime
from omnibase_infra.models.cli.model_skill_remote_terminal_payload import (
    ModelSkillRemoteTerminalPayload,
)

logger = logging.getLogger(__name__)


class SkillRemoteRequestRuntime(ExecutionGraphHostingRuntime):
    """Publish one enveloped command and await its correlated reply (OMN-21110).

    ``RuntimeLocal``'s client mode publishes the bare input model and takes the
    run's correlation id from a field on it. A command whose input model has no
    such field, and whose consumer reads an envelope, needs the id on the
    envelope. No handler is instantiated and no node module is imported: only
    the contract's input model, which validates the command before it is sent.
    """

    def __init__(
        self,
        *args: object,
        tenant_id: str,
        dispatch_record: dict[str, JsonValue],
        **kwargs: object,
    ) -> None:
        cast("Callable[..., None]", super().__init__)(*args, **kwargs)
        self._tenant_id = tenant_id
        self._dispatch_record = dispatch_record

    async def _run_event_driven(self, bus: ProtocolLocalRuntimeBus) -> None:
        declared = cast("dict[str, str]", self._contract["input_model"])
        command = self._build_initial_payload(
            {"module": declared["module"], "class": declared["name"]}
        )
        event_bus = cast("dict[str, list[str]]", self._contract["event_bus"])
        command_topic = event_bus["subscribe_topics"][0]
        correlation_id = uuid.uuid4()
        # Armed before any subscription: a foreign reply is never ours.
        self._expected_correlation_id = correlation_id
        self._wire_correlation_id = correlation_id

        def _listener(
            terminal: ModelContractTerminalTopic,
        ) -> Callable[[object], Awaitable[None]]:
            async def _on_message(message: object) -> None:
                decoded = json.loads(cast("bytes", getattr(message, "value", b"{}")))
                if isinstance(decoded, dict):
                    self._on_terminal_event(decoded, terminal)

            return _on_message

        unsubscribes = []
        try:
            for terminal in resolve_terminal_topics(self._contract):
                unsubscribes.append(
                    await self._subscribe_run_scoped(
                        bus,
                        terminal.topic,
                        _listener(terminal),
                        "runtime_local_terminal",
                    )
                )
            envelope = ModelEventEnvelope[object](
                payload=command,
                correlation_id=correlation_id,
                tenant_id=self._tenant_id,
                event_type=command_topic,
            )
            await bus.publish(
                command_topic,
                str(correlation_id).encode("utf-8"),
                envelope.model_dump_json().encode("utf-8"),
            )
            logger.info(
                "receipt_mode: published command to '%s' (correlation_id=%s); "
                "hosting no handlers",
                command_topic,
                correlation_id,
            )
            try:
                await asyncio.wait_for(
                    self._terminal_received.wait(), timeout=self.timeout
                )
            except TimeoutError:
                logger.warning(
                    "receipt_mode: no reply after %ds (correlation_id=%s)",
                    self.timeout,
                    correlation_id,
                )
                self._result = EnumWorkflowResult.TIMEOUT
        finally:
            for unsubscribe in unsubscribes:
                await unsubscribe()

        reply = (self._terminal_payload or {}).get("payload")
        if isinstance(reply, dict):
            self._handler_result = ModelSkillRemoteTerminalPayload(
                {**reply, "dispatch": self._dispatch_record}
            )
