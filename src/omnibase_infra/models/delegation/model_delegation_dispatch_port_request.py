# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dispatch port node's request: one dispatch call's arguments.

OMN-18925. Mirrors the keyword arguments of
``RuntimeDelegationDispatchPort.dispatch``, in the same order, so the
deployed delegation dispatch port node takes exactly what the port takes.
"""

from __future__ import annotations

from collections.abc import Mapping
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from omnibase_core.models.delegation.wire import ModelDelegationProvenance


class ModelDelegationDispatchPortRequest(BaseModel):
    """One delegation dispatch, with the port's arguments in dispatch order."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    prompt: str
    task_type: str
    correlation_id: UUID
    max_tokens: int | None
    source_file_path: str | None
    source_session_id: str | None
    wait: bool
    execution_timeout_seconds: int | None = None
    terminal_delivery_margin_seconds: int | None = None
    output_schema_key: str | None = None
    quality_contract_mode: str = "extend_task_class"
    acceptance_criteria: tuple[str, ...] = ()
    tenant_id: str | None = None
    provenance: ModelDelegationProvenance | None = None
    backend_id: str | None = None
    no_escalation: bool = False
    response_contract: dict[str, object] | None = None
    system_prompt: str | None = None
    temperature: float | None = None
    response_format: dict[str, object] | None = None
    attribution: Mapping[str, str] | None = None
    model: str | None = None
    named_tests: BaseModel | None = None
    trace_id: UUID | None = None
    queue_wait_ms: int | None = None
    probe_ladder: object | None = None


__all__ = ["ModelDelegationDispatchPortRequest"]
