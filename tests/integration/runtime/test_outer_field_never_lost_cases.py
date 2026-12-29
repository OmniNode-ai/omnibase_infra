# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""outer_field_never_lost: further cases of the per-delivery record (OMN-28674).

A loss that stands only in a middle level, an input alias that is a path, a typed
validation that fails before an envelope handler runs, and the one place where
observation is switched on.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest
from pydantic import AliasChoices, AliasPath, BaseModel, ConfigDict, Field

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.runtime.auto_wiring import handler_wiring
from omnibase_infra.runtime.auto_wiring.handler_wiring import _make_dispatch_callback
from omnibase_infra.runtime.auto_wiring.models import ModelHandlerRef
from tests.helpers.unwrap_loss_checks import Recorder, handler_class, install_recorder
from tests.integration.runtime.test_outer_field_never_lost_ingress import (
    _deliver,
    _Typed,
    _typed,
)

pytestmark = pytest.mark.integration


class AliasedCommand(BaseModel):
    """A registered model whose input alias is a path into ``meta``."""

    model_config = ConfigDict(extra="ignore")

    run_id: str = Field(
        validation_alias=AliasChoices("run_id", AliasPath("meta", "run_id"))
    )


class _Aliased:
    def __init__(self) -> None:
        self.seen: list[object] = []

    async def handle(self, request: AliasedCommand) -> None:
        self.seen.append(request)


class _EnvelopeNamed:
    def __init__(self) -> None:
        self.seen: list[object] = []

    async def handle(self, envelope: object) -> None:
        self.seen.append(envelope)


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    install_recorder(monkeypatch, recorder)
    return recorder


@pytest.mark.asyncio
async def test_outer_field_never_lost_middle_level_only(recorder: Recorder) -> None:
    body = {
        "event_type": "x",
        "payload": {"correlation_id": "c", "payload": {"run_id": "r1"}},
    }
    handler = _Typed()
    await _deliver(body, _typed(handler))
    assert recorder.states == ["domain_field_lost"]
    assert len(handler.seen) == 1


@pytest.mark.asyncio
async def test_outer_field_never_lost_alias_path_of_registered_model(
    recorder: Recorder,
) -> None:
    body = {"meta": {"run_id": "r0"}, "correlation_id": "c", "payload": {"run_id": "r"}}
    handler = _make_dispatch_callback(
        _Aliased(), ModelHandlerRef(name="AliasedCommand", module=__name__)
    )
    await _deliver(body, handler)
    assert recorder.states == ["domain_field_lost"]
    assert "meta" in recorder.calls[0]["declared_keys"]


@pytest.mark.asyncio
async def test_outer_field_never_lost_fallback_envelope_keeps_the_verdict(
    recorder: Recorder,
) -> None:
    handler = _EnvelopeNamed()
    dispatcher = _make_dispatch_callback(
        handler,
        ModelHandlerRef(
            name="Command",
            module="tests.integration.runtime.test_outer_field_never_lost_ingress",
        ),
    )
    body = {
        "pr_numbers": [7],
        "correlation_id": "c",
        "payload": {"correlation_id": "c"},
    }
    await _deliver(body, dispatcher)
    assert len(handler.seen) == 1
    assert recorder.states == ["domain_field_lost"]


def test_outer_field_never_lost_observed_only_where_the_handler_is_fed() -> None:
    """Selection, state key, dead letter and terminal reads never observe."""
    tree = ast.parse(Path(handler_wiring.__file__).read_text(encoding="utf-8"))
    found: Counter[str] = Counter()

    def walk(node: ast.AST, path: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            inner = path
            if isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                inner = (*path, child.name)
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "note_unwrap"
            ):
                found[".".join(path[-2:])] += 1
            walk(child, inner)

    walk(tree, ())
    assert found == {"_make_dispatch_callback._callback": 3}


class _TypedEnvelope:
    def __init__(self) -> None:
        self.seen: list[object] = []

    async def handle(self, envelope: ModelEventEnvelope[object]) -> None:
        self.seen.append(envelope.payload)


def _fail_first_judgement(monkeypatch: pytest.MonkeyPatch) -> None:
    handler = handler_class()
    real = handler.handle
    calls: list[int] = []

    def _first_fails(self: object, request: object) -> object:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("node failed")
        return real(self, request)

    monkeypatch.setattr(handler, "handle", _first_fails)


@pytest.mark.asyncio
async def test_outer_field_never_lost_typed_envelope_site_is_observed(
    recorder: Recorder,
) -> None:
    handler = _TypedEnvelope()
    body = {"pr_numbers": [7], "correlation_id": "c", "payload": {"run_id": "r"}}
    await _deliver(body, _make_dispatch_callback(handler, None))
    assert len(handler.seen) == 1
    assert recorder.states == ["unknown_field_lost"]


@pytest.mark.asyncio
async def test_outer_field_never_lost_failed_level_keeps_a_later_loss(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fail_first_judgement(monkeypatch)
    body = {"pr_numbers": [7], "correlation_id": "c", "payload": {"run_id": "r"}}
    await _deliver(body, _typed(_Typed()))
    assert recorder.states == ["domain_field_lost"]


@pytest.mark.asyncio
async def test_outer_field_never_lost_failure_beside_a_harmless_neighbour(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fail_first_judgement(monkeypatch)
    await _deliver(
        {"run_id": "r1", "correlation_id": "c"}, _typed(_Typed()), _typed(_Typed())
    )
    assert recorder.states == ["not_judged"]
