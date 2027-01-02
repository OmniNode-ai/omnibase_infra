# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""outer_field_never_lost: one record per delivery, through the real ingress.

The real ingress callback, a real frozen dispatch engine and the real dispatch
callback; a recorder stands in for the counter. Each check first demands the
node, so each is red while the node is absent (OMN-28674).
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, ConfigDict

from omnibase_core.models.dispatch.model_dispatch_route import ModelDispatchRoute
from omnibase_infra.enums.enum_message_category import EnumMessageCategory
from omnibase_infra.event_bus.models.model_event_headers import ModelEventHeaders
from omnibase_infra.event_bus.models.model_event_message import ModelEventMessage
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    _make_dispatch_callback,
    _make_event_bus_callback,
    _make_raw_event_projection_callback,
)
from omnibase_infra.runtime.auto_wiring.models import ModelHandlerRef
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine
from tests.helpers.unwrap_loss_checks import (
    Recorder,
    break_node,
    handler_class,
    install_recorder,
)

pytestmark = pytest.mark.integration

_THIS = "tests.integration.runtime.test_outer_field_never_lost_ingress"
_TOPIC = ".".join(["onex", "cmd", "omninode", "unwrap-probe", "v1"])
_PATTERN = "*.cmd.omninode.unwrap-probe.*"
_SECRET_NAME = "user@example.invalid"


class Command(BaseModel):
    """Registered model that declares no transport name but correlation_id."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    correlation_id: str | None = None
    pr_numbers: list[int] = []


class KeyedCommand(BaseModel):
    """Registered model that also declares a transport name of its own."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    correlation_id: str | None = None
    partition_key: str | None = None


class _Typed:
    def __init__(self, before: Callable[[], None] | None = None) -> None:
        self.seen: list[object] = []
        self.before = before

    async def handle(self, request: Command) -> None:
        if self.before is not None:
            self.before()
        self.seen.append(request)


class _TypedKeyed:
    def __init__(self) -> None:
        self.seen: list[object] = []

    async def handle(self, request: KeyedCommand) -> None:
        self.seen.append(request)


class _AsGiven:
    async def handle(self, envelope: object) -> None:
        return None


def _typed(handler: object, model: str = "Command") -> Any:
    return _make_dispatch_callback(
        handler,
        ModelHandlerRef(name=model, module=_THIS),
    )


def _engine(*dispatchers: Any) -> tuple[MessageDispatchEngine, set[str]]:
    engine = MessageDispatchEngine()
    ids: set[str] = set()
    for index, dispatcher in enumerate(dispatchers):
        name = f"probe-{index}"
        ids.add(name)
        engine.register_dispatcher(
            dispatcher_id=name,
            dispatcher=dispatcher,
            category=EnumMessageCategory.COMMAND,
            message_types=None,
        )
        engine.register_route(
            ModelDispatchRoute(
                route_id=f"{name}-route",
                topic_pattern=_PATTERN,
                message_category=EnumMessageCategory.COMMAND,
                dispatcher_id=name,
            )
        )
    engine.freeze()
    return engine, ids


def _callback(
    engine: MessageDispatchEngine,
    ids: set[str],
    group: str | None = "g1",
) -> Callable[..., Awaitable[None]]:
    return _make_event_bus_callback(
        _TOPIC,
        engine,
        result_applier=AsyncMock(),
        allowed_dispatcher_ids=ids,
        consumer_group=group,
    )


def _message(body: object) -> SimpleNamespace:
    return SimpleNamespace(value=json.dumps(body).encode("utf-8"), headers=None)


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    install_recorder(monkeypatch, recorder)
    return recorder


_PLAIN = {"run_id": "r1", "correlation_id": "c"}
_LOSSY = {"pr_numbers": [7], "correlation_id": "c", "payload": {**_PLAIN}}
_UNKNOWN = {_SECRET_NAME: 1, "correlation_id": "c", "payload": {**_PLAIN}}
_KEYED_LOSS = {"partition_key": "p", "correlation_id": "c", "payload": {**_PLAIN}}


async def _deliver(body: object, *dispatchers: Any, group: str | None = "g1") -> None:
    engine, ids = _engine(*dispatchers)
    await _callback(engine, ids, group)(_message(body))


@pytest.mark.asyncio
async def test_outer_field_never_lost_nothing_lost(recorder: Recorder) -> None:
    handler = _Typed()
    await _deliver(_PLAIN, _typed(handler))
    assert recorder.states == ["nothing_lost"]
    assert recorder.calls[0]["consumer_group"] == "g1"
    assert recorder.calls[0]["topic"] == _TOPIC
    assert len(handler.seen) == 1


@pytest.mark.asyncio
async def test_outer_field_never_lost_domain_field_lost(recorder: Recorder) -> None:
    handler = _Typed()
    await _deliver(_LOSSY, _typed(handler))
    assert recorder.states == ["domain_field_lost"]
    assert "pr_numbers" in recorder.calls[0]["declared_keys"]
    assert handler.seen, "observation must not stop the message"
    assert "[7]" not in repr(recorder.calls)


@pytest.mark.asyncio
async def test_outer_field_never_lost_unknown_name_never_written(
    recorder: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    await _deliver(_UNKNOWN, _typed(_Typed()))
    assert recorder.states == ["unknown_field_lost"]
    assert recorder.calls[0]["unknown_key_count"] == 1
    assert _SECRET_NAME not in repr(recorder.calls)
    assert _SECRET_NAME not in caplog.text


@pytest.mark.asyncio
async def test_outer_field_never_lost_not_judged_when_node_raises(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = break_node(monkeypatch)
    handler = _Typed()
    await _deliver(_LOSSY, _typed(handler))
    assert calls, "the node was never asked"
    assert recorder.states == ["not_judged"]
    assert len(handler.seen) == 1


@pytest.mark.asyncio
async def test_outer_field_never_lost_counter_failure_after_verdict(
    recorder: Recorder,
) -> None:
    recorder.fail = True
    handler = _Typed()
    await _deliver(_LOSSY, _typed(handler))
    assert len(recorder.calls) == 1
    assert len(handler.seen) == 1


@pytest.mark.asyncio
async def test_outer_field_never_lost_handler_without_extraction(
    recorder: Recorder,
) -> None:
    await _deliver(_LOSSY, _make_dispatch_callback(_AsGiven(), None))
    assert recorder.states == ["handler_without_watched_extraction"]


class _PassThroughEngine(MessageDispatchEngine):
    """Hands the dispatcher the ingress envelope itself, with no wrapper."""

    def __init__(self, dispatcher: Any) -> None:
        super().__init__()
        self._pass_to = dispatcher

    async def dispatch(self, topic: str, envelope: Any, **_: Any) -> Any:
        await self._pass_to(envelope)


@pytest.mark.asyncio
async def test_outer_field_never_lost_no_level_peeled(recorder: Recorder) -> None:
    engine = _PassThroughEngine(_typed(_Typed()))
    engine.freeze()
    await _callback(engine, {"probe-0"})(_message(_PLAIN))
    assert recorder.states == ["no_level_peeled"]


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"{", b'["a"]'], ids=["undecodable", "array"])
async def test_outer_field_never_lost_no_handler_reached(
    recorder: Recorder, body: bytes
) -> None:
    engine, ids = _engine(_typed(_Typed()))
    if body.startswith(b"["):
        engine = MessageDispatchEngine()
        engine.freeze()
    callback = _callback(engine, ids)
    await callback(SimpleNamespace(value=body, headers=None))
    assert recorder.states == ["no_handler_reached"]


@pytest.mark.asyncio
async def test_outer_field_never_lost_early_return_counts_once(
    recorder: Recorder,
) -> None:
    engine, ids = _engine(_typed(_Typed()))
    await _callback(engine, ids)(object())
    assert recorder.states == ["no_handler_reached"]
    assert recorder.calls[0]["topic"] == _TOPIC


@pytest.mark.asyncio
async def test_outer_field_never_lost_exception_counts_once(
    recorder: Recorder,
) -> None:
    def _boom() -> None:
        raise RuntimeError("handler failed")

    await _deliver(_PLAIN, _typed(_Typed(before=_boom)))
    assert recorder.states == ["nothing_lost"]


@pytest.mark.asyncio
async def test_outer_field_never_lost_cancellation_counts_once(
    recorder: Recorder,
) -> None:
    def _cancel() -> None:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await _deliver(_LOSSY, _typed(_Typed(before=_cancel)))
    assert recorder.states == ["domain_field_lost"]


@pytest.mark.asyncio
async def test_outer_field_never_lost_record_written_at_the_end(
    recorder: Recorder,
) -> None:
    during: list[int] = []
    handler = _Typed(before=lambda: during.append(len(recorder.calls)))
    await _deliver(_PLAIN, _typed(handler))
    assert during == [0]
    assert len(recorder.calls) == 1


@pytest.mark.asyncio
async def test_outer_field_never_lost_two_groups_two_counts(
    recorder: Recorder,
) -> None:
    await _deliver(_PLAIN, _typed(_Typed()), group="g1")
    await _deliver(_PLAIN, _typed(_Typed()), group="g2")
    assert [call["consumer_group"] for call in recorder.calls] == ["g1", "g2"]


@pytest.mark.asyncio
async def test_outer_field_never_lost_group_unknown(recorder: Recorder) -> None:
    await _deliver(_PLAIN, _typed(_Typed()), group=None)
    assert recorder.calls[0]["consumer_group"] == "group unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize("keyed_first", [True, False])
async def test_outer_field_never_lost_second_dispatcher_loss_wins(
    recorder: Recorder, keyed_first: bool
) -> None:
    plain = _typed(_Typed())
    keyed = _typed(_TypedKeyed(), "KeyedCommand")
    order = (keyed, plain) if keyed_first else (plain, keyed)
    await _deliver(_KEYED_LOSS, *order)
    assert recorder.states == ["domain_field_lost"]


@pytest.mark.asyncio
async def test_outer_field_never_lost_failure_beside_proven_loss(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    handler = handler_class()
    real = handler.handle
    calls: list[int] = []

    def _first_fails(self: object, request: object) -> object:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("node failed")
        return real(self, request)

    monkeypatch.setattr(handler, "handle", _first_fails)
    await _deliver(_LOSSY, _typed(_Typed()), _typed(_Typed()))
    assert recorder.states == ["domain_field_lost"]


@pytest.mark.asyncio
async def test_outer_field_never_lost_second_attempt_changes_nothing(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    handler = _Typed()
    inner = _typed(handler)

    async def _twice(envelope: Any) -> Any:
        await inner(envelope)
        break_node(monkeypatch)
        return await inner(envelope)

    await _deliver(_PLAIN, _twice)
    assert len(handler.seen) == 2
    assert recorder.states == ["nothing_lost"]


@pytest.mark.asyncio
async def test_outer_field_never_lost_no_dispatcher_beside_attempts(
    recorder: Recorder,
) -> None:
    empty = MessageDispatchEngine()
    empty.freeze()
    await _callback(empty, {"probe-0"})(_message(_PLAIN))
    await _deliver(_PLAIN, _typed(_Typed()))
    assert recorder.states == ["no_handler_reached", "nothing_lost"]


@pytest.mark.asyncio
async def test_outer_field_never_lost_raw_projection_writes_no_record(
    recorder: Recorder,
) -> None:
    handler_class()
    engine, ids = _engine(_make_dispatch_callback(_AsGiven(), None))
    callback = _make_raw_event_projection_callback(
        _TOPIC,
        engine,
        AsyncMock(),
        allowed_dispatcher_ids=ids,
        consumer_group="g1",
    )
    await callback(
        ModelEventMessage(
            topic=_TOPIC,
            value=b"{}",
            headers=ModelEventHeaders(
                source="probe", event_type="probe", timestamp=datetime.now(UTC)
            ),
        )
    )
    assert recorder.calls == []
