# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Kafka-half fan-out seam reconciled to the shared core resolver (OMN-14403 §6ii).

Proves the infra ``fanout_seam`` + ``_normalize_handler_result`` fan-out branch
delegate their pure logic to ``omnibase_core.runtime.runtime_fanout_resolver`` (the
same resolver ``LocalRuntimeBusAdapter`` calls) and publish the validated batch
unconditionally (OMN-26800 removed the environment seam). §6ii ONLY — the §8.1 causation/tenant
carry is a separate lane and is intentionally NOT wired here.
"""

from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel, ConfigDict

from omnibase_core.models.errors import ModelOnexError
from omnibase_infra.runtime.auto_wiring.fanout_seam import (
    is_fanout_sequence,
    normalize_fanout_sequence,
)
from omnibase_infra.topics.platform_topic_suffixes import SUFFIX_NODE_HEARTBEAT

_ENV = "ONEX_MULTI_EVENT_PUBLISH_SEAM"
_TOPIC = SUFFIX_NODE_HEARTBEAT


class ModelAlpha(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int = 0


class ModelBeta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int = 0


# A stand-in for the routing carrier the shared resolver rejects (keyed by name).
class ModelEventEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    payload: int = 0


class TestSharedResolverDelegation:
    def test_is_fanout_sequence_is_the_core_symbol(self) -> None:
        # Imported from core via fanout_seam's re-export — one definition, not two.
        from omnibase_core.runtime import runtime_fanout_resolver as core

        assert is_fanout_sequence is core.is_fanout_sequence

    def test_validates_batch(self) -> None:
        a, b = ModelAlpha(value=1), ModelBeta(value=2)
        out = normalize_fanout_sequence([a, b], "handler")
        assert out == [a, b]

    def test_rejects_carrier_via_core(self) -> None:
        with pytest.raises(ModelOnexError, match="routing carrier"):
            normalize_fanout_sequence([ModelEventEnvelope()], "handler")

    def test_rejects_non_model_via_core(self) -> None:
        with pytest.raises(ModelOnexError, match="not a BaseModel"):
            normalize_fanout_sequence([ModelAlpha(), "x"], "handler")


class TestNormalizeHandlerResultFanoutBranch:
    @pytest.mark.parametrize("seam_env", [None, "0", "1"])
    def test_failure_topic_default_bare_sequence_is_published_batch(
        self, monkeypatch: pytest.MonkeyPatch, seam_env: str | None
    ) -> None:
        """OMN-26800: the batch is published whatever the removed variable says."""
        if seam_env is None:
            monkeypatch.delenv(_ENV, raising=False)
        else:
            monkeypatch.setenv(_ENV, seam_env)
        from omnibase_infra.runtime.auto_wiring.handler_wiring import (
            _normalize_handler_result,
        )

        envelope = {"correlation_id": "c", "topic": _TOPIC}
        result = _normalize_handler_result(
            [ModelAlpha(value=1), ModelBeta(value=2)], envelope, "handler"
        )
        assert result is not None
        assert len(result.output_events) == 2

    def test_no_environment_switch_remains(self) -> None:
        from omnibase_infra.runtime.auto_wiring import handler_wiring

        assert not hasattr(handler_wiring, "ENV_MULTI_EVENT_PUBLISH_SEAM")
        assert not hasattr(handler_wiring, "multi_event_seam_enabled")


class TestLegacyNoBusSequenceReturns:
    def test_event_model_free_callback_preserves_empty_sequence_noop(self) -> None:
        from omnibase_infra.runtime.auto_wiring.handler_wiring import (
            _make_dispatch_callback,
        )

        class Handler:
            def handle(self, _envelope: object) -> list[str]:
                return []

        callback = _make_dispatch_callback(Handler(), None)

        assert asyncio.run(callback({"topic": _TOPIC})) == []

    def test_event_model_free_callback_preserves_string_sequence_intent_marker(
        self,
    ) -> None:
        from omnibase_infra.runtime.auto_wiring.handler_wiring import (
            _make_dispatch_callback,
        )

        class Handler:
            def handle(self, _envelope: object) -> list[str]:
                return ["inference-intent"]

        callback = _make_dispatch_callback(Handler(), None)

        assert asyncio.run(callback({"topic": _TOPIC})) == ["inference-intent"]
