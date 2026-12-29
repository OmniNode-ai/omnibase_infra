# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""outer_field_never_lost: what the handler gets is the same, whatever observes.

Each check first demands the node, so it is red while the node is absent, and
then compares the handler's argument with the extraction of today, byte for byte,
with the node and the counter failing (OMN-28674).
"""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from omnibase_infra.runtime.auto_wiring import handler_wiring
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    PayloadTypeMatcher,
    _extract_dispatch_payload,
    _make_dispatch_callback,
)
from omnibase_infra.runtime.auto_wiring.models import ModelHandlerRef
from tests.helpers.unwrap_loss_checks import (
    Recorder,
    break_node,
    handler_class,
    install_recorder,
)

pytestmark = pytest.mark.unit

_THIS = "tests.unit.runtime.auto_wiring.test_outer_field_never_lost_peeled_result"


class Command(BaseModel):
    model_config = ConfigDict(extra="ignore")

    run_id: str
    repos: list[str] = []


class _Probe:
    def __init__(self) -> None:
        self.seen: list[object] = []

    async def handle(self, request: Command) -> None:
        self.seen.append(request)


def _envelope() -> dict[str, object]:
    return {
        "payload": {
            "payload": {"run_id": "r1", "repos": ["a"]},
            "correlation_id": "c",
            "only_these": [1],
        },
        "__bindings": {},
        "__debug_trace": {"topic": "t"},
    }


def _bytes(value: object) -> bytes:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(value, sort_keys=False).encode("utf-8")


@pytest.mark.parametrize("failure", ["node", "counter", "node_and_counter", "none"])
@pytest.mark.asyncio
async def test_outer_field_never_lost_handler_argument_unchanged(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    handler_class()
    if "node" in failure:
        break_node(monkeypatch)
    install_recorder(monkeypatch, Recorder(fail="counter" in failure))
    expected = Command.model_validate(_extract_dispatch_payload(_envelope(), Command))
    probe = _Probe()
    callback = _make_dispatch_callback(
        probe, ModelHandlerRef(name="Command", module=_THIS)
    )
    await callback(_envelope())
    assert [_bytes(item) for item in probe.seen] == [_bytes(expected)]
    assert _extract_dispatch_payload(_envelope(), Command) == {
        "run_id": "r1",
        "repos": ["a"],
    }


def test_outer_field_never_lost_selection_gives_no_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first candidate wins, so selection must judge nothing."""
    handler = handler_class()
    calls: list[int] = []
    real = handler.handle

    def _count(self: object, request: object) -> object:
        calls.append(1)
        return real(self, request)

    monkeypatch.setattr(handler, "handle", _count)
    matcher = PayloadTypeMatcher(ModelHandlerRef(name="Command", module=_THIS))
    wrapped = {"payload": {"run_id": "r1"}, "correlation_id": "c"}
    assert matcher({"run_id": "r1", "payload": {}, "event_type": "x"}) is True
    assert matcher(wrapped) is True
    assert calls == []


# The direct callers of the extraction: enclosing path -> (calls, observed).
# Every new or moved call changes this table, and a reader must then say whether
# the selected handler gets that result. The raw projection callback does no
# extraction at all, so it writes no record and is not in the table.
_CALLERS: dict[str, tuple[int, bool]] = {
    # typed envelope, def-B input and event_model: what the handler receives
    "_make_dispatch_callback._callback": (3, True),
    # dispatcher selection asks about a candidate, it does not deliver
    "PayloadTypeMatcher.__call__": (1, False),
    # correlation and dead-letter reads after the fact
    "_normalize_handler_result": (1, False),
    "_route_projection_error_to_dlq": (1, False),
    "_emit_projection_terminal_event": (1, False),
    # the state key is read before the handler runs, not the handler's input
    "_make_stateful_dispatch_callback._callback": (1, False),
}


def _calls_by_function() -> Counter[str]:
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
                and child.func.id == "_extract_dispatch_payload"
            ):
                found[".".join(path[-2:])] += 1
            walk(child, inner)

    walk(tree, ())
    return found


def test_outer_field_never_lost_eight_callers_are_listed() -> None:
    handler_class()
    assert _calls_by_function() == {name: n for name, (n, _) in _CALLERS.items()}
    assert sum(n for n, _ in _CALLERS.values()) == 8
