# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the unwrap-loss checks ask of the build (OMN-28674).

The node is not built yet. These checks read its names from ``layout.json`` and
fail with a named reason while it is absent. The count seam they expect is:

The ``process_unwrap_loss_counter`` that the auto-wiring hands to the ingress
wrapper returns an object with ``record_delivery(*, consumer_group, topic, state, declared_keys,
unknown_key_count)``. It is called once per delivery, when the ingress callback
leaves, by whatever way. ``state`` is one of ``STATES`` (a ``StrEnum`` value
compares equal). ``declared_keys`` holds only names that a schema declares.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope

FIXTURES = Path(__file__).parents[1] / "unit/runtime/fixtures/unwrap_loss_frame"
COUNTER_ACCESSOR = "process_unwrap_loss_counter"
STATES = (
    "no_level_peeled",
    "nothing_lost",
    "domain_field_lost",
    "unknown_field_lost",
    "not_judged",
    "handler_without_watched_extraction",
    "no_handler_reached",
)
WRAPPER_KEYS = frozenset({"__bindings", "__debug_trace"})
WIRING_MODULE = "omnibase_infra.runtime.auto_wiring.handler_wiring"
NOT_BUILT = "node_unwrap_loss_compute is not built"


def layout() -> dict[str, Any]:
    return json.loads((FIXTURES / "layout.json").read_text(encoding="utf-8"))


def hand_answers() -> list[dict[str, Any]]:
    data = json.loads((FIXTURES / "hand_answers.json").read_text(encoding="utf-8"))
    return list(data["rows"])


def envelope_field_names() -> frozenset[str]:
    return frozenset(ModelEventEnvelope.model_fields)


def load(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        pytest.fail(f"{NOT_BUILT}: {exc.name} is missing")


def handler_class() -> Any:
    return load(layout()["handler_module"]).NodeUnwrapLossCompute


def request_model() -> Any:
    package = layout()["model_package"]
    return load(
        f"{package}.model_unwrap_loss_compute_request"
    ).ModelUnwrapLossComputeRequest


@dataclass
class Recorder:
    """A counter that records each call and can be told to fail."""

    fail: bool = False
    calls: list[dict[str, Any]] = field(default_factory=list)

    def record_delivery(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("counter failed")

    @property
    def states(self) -> list[str]:
        return [str(call["state"]) for call in self.calls]


def install_recorder(monkeypatch: pytest.MonkeyPatch, recorder: Recorder) -> None:
    wiring = importlib.import_module(WIRING_MODULE)
    monkeypatch.setattr(wiring, COUNTER_ACCESSOR, lambda: recorder)


def break_node(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Make the node raise; return the list that counts its calls."""
    handler = handler_class()
    calls: list[int] = []

    def _raise(self: object, request: object) -> object:
        calls.append(1)
        raise RuntimeError("node failed")

    monkeypatch.setattr(handler, "handle", _raise)
    return calls
