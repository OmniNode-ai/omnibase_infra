# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A fan-out return from a wired handler is published with no environment switch (OMN-26800)."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel, ConfigDict

from omnibase_infra.runtime.auto_wiring.handler_wiring import _make_dispatch_callback
from omnibase_infra.topics.platform_topic_suffixes import SUFFIX_NODE_HEARTBEAT

_ENV = "ONEX_MULTI_EVENT_PUBLISH_SEAM"


class ModelAlpha(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int = 0


class ModelBeta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int = 0


class _FanoutHandler:
    def handle(self, _envelope: object) -> list[BaseModel]:
        return [ModelAlpha(value=1), ModelBeta(value=2)]


@pytest.mark.integration
@pytest.mark.parametrize("seam_env", [None, "0", "1"])
def test_wired_dispatch_callback_publishes_fanout_batch(
    monkeypatch: pytest.MonkeyPatch, seam_env: str | None
) -> None:
    if seam_env is None:
        monkeypatch.delenv(_ENV, raising=False)
    else:
        monkeypatch.setenv(_ENV, seam_env)

    callback = _make_dispatch_callback(_FanoutHandler(), None)
    result = asyncio.run(
        callback({"correlation_id": "c", "topic": SUFFIX_NODE_HEARTBEAT})
    )

    assert result is not None
    assert len(result.output_events) == 2
