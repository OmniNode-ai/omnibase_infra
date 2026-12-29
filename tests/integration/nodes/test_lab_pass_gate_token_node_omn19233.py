# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19233: node_lab_pass_gate_token_compute through its contract.

The handler and both models are resolved from the node's ``contract.yaml``.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

pytestmark = pytest.mark.integration

_NODE_PACKAGE = "omnibase_infra.nodes.node_lab_pass_gate_token_compute"
_OPERATION = "lab_pass.gate_token"


def _contract() -> dict[str, Any]:
    package = importlib.import_module(_NODE_PACKAGE)
    contract_path = Path(str(package.__file__)).parent / "contract.yaml"
    loaded = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _routed_entry(contract: dict[str, Any]) -> dict[str, Any]:
    for entry in contract["handler_routing"]["handlers"]:
        if entry["operation"] == _OPERATION:
            return entry
    raise AssertionError(f"no handler routed for {_OPERATION}")


def _dispatch(payload: dict[str, Any]) -> Any:
    contract = _contract()
    entry = _routed_entry(contract)
    handler_cls = getattr(
        importlib.import_module(entry["handler"]["module"]), entry["handler"]["name"]
    )
    input_cls = getattr(
        importlib.import_module(entry["input_model"]["module"]),
        entry["input_model"]["name"],
    )
    output_cls = getattr(
        importlib.import_module(entry["output_model"]["module"]),
        entry["output_model"]["name"],
    )
    result = handler_cls().handle(input_cls(**payload))
    assert isinstance(result, output_cls)
    return result


def _read(
    lane: str, kind: str, *, receipt: dict[str, Any] | None = None, passed: bool = False
) -> dict[str, Any]:
    return {"lane": lane, "kind": kind, "receipt": receipt, "passed": passed}


def _payload(any_of: list[dict[str, Any]], **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "lab_dev_lane": "k8s-dev",
        "any_of": any_of,
        "all_of": [],
        "exact_selection": False,
        "timed_out": False,
    }
    payload.update(overrides)
    return payload


def _both_absent() -> dict[str, Any]:
    return _payload([_read("k8s-dev", "absent"), _read("other-lane", "absent")])


def test_contract_top_level_models_match_routed_entry() -> None:
    contract = _contract()
    entry = _routed_entry(contract)
    assert contract["input_model"] == entry["input_model"]
    assert contract["output_model"] == entry["output_model"]


def test_golden_chain_absent_then_pass() -> None:
    first = _dispatch(_both_absent())
    assert first.token == "ABSENT"
    assert first.lane_tokens == {}
    second = _dispatch(
        _payload(
            [
                _read(
                    "k8s-dev",
                    "receipt",
                    receipt={"result": "PASS", "checks": [{"outcome": "ok"}]},
                    passed=True,
                ),
                _read("other-lane", "absent"),
            ]
        )
    )
    assert second.token == "PASS"


def test_error_chain_any_of_unmet_on_fail() -> None:
    result = _dispatch(
        _payload(
            [
                _read("k8s-dev", "absent"),
                _read(
                    "other-lane",
                    "receipt",
                    receipt={"result": "FAIL", "checks": [{"outcome": "fail"}]},
                    passed=False,
                ),
            ]
        )
    )
    assert result.token == "ANY_OF_UNMET"


def test_error_chain_timed_out() -> None:
    result = _dispatch(_both_absent() | {"timed_out": True})
    assert result.token == "TIMED_OUT"


def test_delivery_gate_script_agrees_with_contract_route() -> None:
    payload = _both_absent()
    script = importlib.import_module("scripts.ci.lab_pass_receipt")
    assert script._decide_gate_token(**payload).token == _dispatch(payload).token


_MODELS = "omnibase_infra.handlers.handler_lab_pass_gate_token"


@pytest.mark.parametrize(
    ("module", "name", "fields"),
    [
        ("model_lab_pass_gate_check", "ModelLabPassGateCheck", {"outcome": "ok"}),
        (
            "model_lab_pass_gate_receipt",
            "ModelLabPassGateReceipt",
            {"result": "PASS", "checks": ()},
        ),
        (
            "model_lab_pass_gate_lane_read",
            "ModelLabPassGateLaneRead",
            {"lane": "k8s-dev", "kind": "absent", "receipt": None, "passed": False},
        ),
    ],
)
def test_read_models_are_frozen_and_ignore_unread_fields(
    module: str, name: str, fields: dict[str, Any]
) -> None:
    model_cls = getattr(importlib.import_module(f"{_MODELS}.{module}"), name)
    from_dict = model_cls.model_validate(fields | {"unread": 1})
    from_object = model_cls.model_validate(SimpleNamespace(**fields, unread=1))
    assert from_dict == from_object
    with pytest.raises(ValidationError):
        setattr(from_dict, next(iter(fields)), None)
