# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A node contract that declares a worker-lane producer has its topics bound (OMN-27556).

A worker lane starts the lane work orchestrator and sends each outcome as one event: it
produces the ingress topic and consumes the step-completed, transition and terminal topics.
A developer login with no binding for them is refused topic metadata with
TOPIC_AUTHORIZATION_FAILED, so every contract that declares those topic roles must be
covered by a binding in developer-principal-bindings.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parents[4]
BINDINGS = ROOT / "deploy/lab/developer-principal-bindings.yaml"
FIXTURE_CONTRACT = ROOT / "tests/fixtures/worker_lane_producer/contract.yaml"
NODES = ROOT / "src/omnibase_infra/nodes"
PRODUCED_ROLES = ("ingress",)
CONSUMED_ROLES = ("step_completed", "transition", "terminal")


def worker_lane_roles(contract: dict[str, Any]) -> dict[str, str]:
    """The worker-lane topic roles a contract declares; empty for any other contract."""
    roles = contract.get("topic_roles") or {}
    wanted = PRODUCED_ROLES + CONSUMED_ROLES
    if not all(role in roles for role in wanted):
        return {}
    return {role: roles[role] for role in wanted}


def uncovered(contract: dict[str, Any], bindings: dict[str, Any]) -> list[str]:
    """Each worker-lane topic the bindings do not cover in the direction a lane needs."""
    roles = worker_lane_roles(contract)
    if not roles:
        return []
    bound = {
        (b["physical_topic"], b.get("direction", "produce"))
        for b in bindings["bindings"]
    }
    missing = [
        f"{roles[role]} produce"
        for role in PRODUCED_ROLES
        if (roles[role], "produce") not in bound
    ]
    missing += [
        f"{roles[role]} consume"
        for role in CONSUMED_ROLES
        if (roles[role], "consume") not in bound
    ]
    return missing


def shipped_bindings() -> dict[str, Any]:
    return yaml.safe_load(BINDINGS.read_text())


def fixture_contract() -> dict[str, Any]:
    return yaml.safe_load(FIXTURE_CONTRACT.read_text())


def test_worker_lane_binding_covered_for_the_orchestrator_contract() -> None:
    contract = fixture_contract()
    assert len(worker_lane_roles(contract)) == 4  # positive control: not vacuous
    assert uncovered(contract, shipped_bindings()) == []


def test_worker_lane_binding_covered_for_every_node_contract_in_the_repo() -> None:
    contracts = sorted(NODES.glob("*/contract.yaml"))
    assert contracts  # positive control: the glob found contracts
    for path in contracts:
        contract = yaml.safe_load(path.read_text()) or {}
        assert uncovered(contract, shipped_bindings()) == [], str(path)


def test_worker_lane_binding_covered_fails_when_a_topic_has_no_binding() -> None:
    bindings = shipped_bindings()
    for topic in (
        "onex.cmd.omnimarket.lane-work-event.v1",
        "onex.evt.omnimarket.lane-work-step-completed.v1",
        "onex.evt.omnimarket.lane-work-transition.v1",
        "onex.evt.omnimarket.lane-work-terminal.v1",
    ):
        broken = {
            **bindings,
            "bindings": [
                b for b in bindings["bindings"] if b["physical_topic"] != topic
            ],
        }
        assert uncovered(fixture_contract(), broken), topic


def test_worker_lane_binding_covered_fails_for_a_new_worker_lane_topic() -> None:
    contract = fixture_contract()
    contract["topic_roles"]["terminal"] = "onex.evt.example.lane-terminal-new.v1"
    assert uncovered(contract, shipped_bindings()) == [
        "onex.evt.example.lane-terminal-new.v1 consume"
    ]


def test_worker_lane_binding_covered_ignores_a_contract_without_the_roles() -> None:
    assert worker_lane_roles({"topic_roles": {"ingress": "x"}}) == {}
    assert uncovered({}, shipped_bindings()) == []
