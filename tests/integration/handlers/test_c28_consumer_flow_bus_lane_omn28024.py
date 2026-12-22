# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The C28 handler reads a lane through the real bus observer with no docker (OMN-28024).

Ticket: OMN-28024
"""

from __future__ import annotations

import asyncio
import shutil

import pytest

from omnibase_core.container import ModelONEXContainer
from omnibase_infra.handlers.handler_c28_consumer_flow import HandlerC28ConsumerFlow
from omnibase_infra.models.model_c28_consumer_flow_request import (
    ModelC28ConsumerFlowRequest,
)


def test_an_unreachable_lane_reads_could_not_run_without_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A container that carries no lane reader reads could_not_run, never a pass, and never needs docker."""
    monkeypatch.setattr(shutil, "which", lambda *_a, **_k: None)
    request = ModelC28ConsumerFlowRequest(
        compose_project="omnibase-infra-sample",
        base_url="http://127.0.0.1:1",
        lane_access="bus",
        timeout_seconds=20.0,
    )

    result = asyncio.run(HandlerC28ConsumerFlow(ModelONEXContainer()).handle(request))

    assert result.outcome == "could_not_run"
    assert result.success is False
