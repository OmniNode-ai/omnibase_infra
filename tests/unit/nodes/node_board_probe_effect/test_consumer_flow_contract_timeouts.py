# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The board probe's timeouts and poll interval come from the node contract (OMN-28043)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
import yaml

from omnibase_infra.nodes.node_board_probe_effect import contract_topics
from omnibase_infra.nodes.node_board_probe_effect.handlers import (
    _consumer_flow_constants as constants,
)
from omnibase_infra.nodes.node_board_probe_effect.handlers._consumer_flow_lane import (
    ConsumerFlowLane,
)
from omnibase_infra.nodes.node_board_probe_effect.handlers.handler_docker_forwarder_state_reader import (
    FORWARDER_STATE_TIMEOUT_SECONDS,
    HandlerDockerForwarderStateReader,
)

pytestmark = pytest.mark.unit

_NODE_DIR = Path(contract_topics.__file__).resolve().parent
_HANDLERS = _NODE_DIR / "handlers"
_SOURCES = (
    _HANDLERS / "_consumer_flow_collection.py",
    _HANDLERS / "_consumer_flow_lane.py",
    _HANDLERS / "handler_docker_forwarder_state_reader.py",
)
_CONTRACT = yaml.safe_load((_NODE_DIR / "contract.yaml").read_text(encoding="utf-8"))

_CONSTANT_TO_KEY = {
    "NEGATIVE_PYTEST_TIMEOUT_SECONDS": "negative_pytest_seconds",
    "DOCKER_INSPECT_TIMEOUT_SECONDS": "docker_inspect_seconds",
    "DOCKER_LOGS_TIMEOUT_SECONDS": "docker_logs_seconds",
    "DOCKER_RUN_TIMEOUT_SECONDS": "docker_run_seconds",
    "LIVE_GROUPS_TIMEOUT_SECONDS": "live_groups_seconds",
    "RPK_TIMEOUT_SECONDS": "rpk_seconds",
    "SEAM_DLQ_CONSUME_TIMEOUT_SECONDS": "seam_dlq_consume_seconds",
    "SEAM_DLQ_POLL_SECONDS": "seam_dlq_poll_seconds",
    "HTTP_TIMEOUT_SECONDS": "http_seconds",
}


@pytest.mark.parametrize(("name", "key"), sorted(_CONSTANT_TO_KEY.items()))
def test_constant_is_the_contract_value(name: str, key: str) -> None:
    assert getattr(constants, name) == float(_CONTRACT["consumer_flow_timeouts"][key])


def test_forwarder_timeout_is_the_contract_value() -> None:
    declared = float(_CONTRACT["forwarder_state_timeouts"]["docker_seconds"])
    assert declared == FORWARDER_STATE_TIMEOUT_SECONDS
    reader = HandlerDockerForwarderStateReader()
    assert reader._timeout_seconds == declared


def test_signature_defaults_are_the_contract_values() -> None:
    rpk = inspect.signature(ConsumerFlowLane.rpk).parameters["timeout"].default
    run = inspect.signature(ConsumerFlowLane._run).parameters["timeout"].default
    assert rpk == constants.RPK_TIMEOUT_SECONDS
    assert run == constants.DOCKER_RUN_TIMEOUT_SECONDS


def _numeric_timeout_literals(text: str) -> list[str]:
    """Numeric literals bound to a timeout name, defaulted to one, or passed to ``sleep``."""
    found: list[str] = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            positional = [*node.args.posonlyargs, *node.args.args]
            pairs = list(
                zip(
                    positional[len(positional) - len(node.args.defaults) :],
                    node.args.defaults,
                    strict=True,
                )
            ) + [
                (arg, default)
                for arg, default in zip(
                    node.args.kwonlyargs, node.args.kw_defaults, strict=True
                )
                if default is not None
            ]
            for arg, default in pairs:
                if (
                    "timeout" in arg.arg
                    and isinstance(default, ast.Constant)
                    and isinstance(default.value, int | float)
                ):
                    found.append(f"{arg.arg}={default.value}")
        if isinstance(node, ast.keyword) and node.arg and "timeout" in node.arg:
            if isinstance(node.value, ast.Constant) and isinstance(
                node.value.value, int | float
            ):
                found.append(f"{node.arg}={node.value.value}")
        if isinstance(node, ast.Call):
            callee = node.func
            name = (
                callee.attr
                if isinstance(callee, ast.Attribute)
                else getattr(callee, "id", "")
            )
            if name == "sleep" and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(
                    first.value, int | float
                ):
                    found.append(f"sleep({first.value})")
        if isinstance(node, ast.AnnAssign | ast.Assign):
            targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
            value = node.value
            for target in targets:
                label = getattr(target, "attr", getattr(target, "id", ""))
                if (
                    "timeout" in label.lower()
                    and isinstance(value, ast.Constant)
                    and isinstance(value.value, int | float)
                ):
                    found.append(f"{label}={value.value}")
    return found


def test_handler_sources_hold_no_timeout_literal() -> None:
    found = {
        path.name: _numeric_timeout_literals(path.read_text(encoding="utf-8"))
        for path in _SOURCES
    }
    assert {name: lits for name, lits in found.items() if lits} == {}


@pytest.mark.parametrize(
    ("planted", "expected"),
    [
        ("def f(timeout: float = 60.0):\n    pass\n", "timeout=60.0"),
        ("run(cmd, timeout=900)\n", "timeout=900"),
        ("lane.sleep(10)\n", "sleep(10)"),
        ("self.http_timeout = 30.0\n", "http_timeout=30.0"),
    ],
)
def test_the_scan_catches_a_planted_literal(planted: str, expected: str) -> None:
    assert _numeric_timeout_literals(planted) == [expected]


@pytest.mark.parametrize(
    "mapping",
    [
        {},
        {"consumer_flow_timeouts": {}},
        {"consumer_flow_timeouts": {"rpk_seconds": 0}},
        {"consumer_flow_timeouts": {"rpk_seconds": -5}},
        {"consumer_flow_timeouts": {"rpk_seconds": True}},
        {"consumer_flow_timeouts": {"rpk_seconds": "60"}},
        {"consumer_flow_timeouts": ["rpk_seconds"]},
    ],
)
def test_missing_or_invalid_contract_timeout_raises(
    monkeypatch: pytest.MonkeyPatch, mapping: dict[str, object]
) -> None:
    monkeypatch.setattr(constants, "_contract_mapping", lambda: mapping)
    with pytest.raises(ValueError, match="consumer_flow_timeouts"):
        constants.contract_timeout("consumer_flow_timeouts", "rpk_seconds")
