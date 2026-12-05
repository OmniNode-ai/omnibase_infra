# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26725: the live reads in ``contracts/OMN-26725.yaml`` are host-bound and well formed.

The reads of the dev broker, the dev runtime container and the ticket transition path need
the host that runs the dev containers (h201). A hosted runner and the gate host have no
Docker there, so each read is a local Done gate item that reaches h201 through the workspace
``onex lab-work run`` on the dev bus lane at the checked-out sha and binds no hosted
criterion; the shape item that runs this test carries AC1 to AC3 (the shape of
``tests/ci/test_contract_omn26316_ac4_live_read.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

_CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-26725.yaml"
_WRAPPER = '"${OMNI_HOME:?}/omnibase_infra/scripts/onex"'
_LIVE_ITEMS = (
    "dod-omn26725-deploy-dev-pins-written",
    "dod-omn26725-dev-runtime-env-read-back",
    "dod-omn26725-transition-topic-consumer-read",
    "dod-omn26725-transition-reaches-terminal",
    "dod-omn26725-refusal-terminal-deployed",
)
_SHAPE_ITEM = "dod-omn26725-live-reads-shape"


def _items() -> dict[str, dict[str, Any]]:
    document = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    return {i["id"]: i for i in document["dod_evidence"]}


def _command(item_id: str) -> str:
    (check,) = _items()[item_id]["checks"]
    assert check["check_type"] == "command"
    return str(check["check_value"])


@pytest.mark.parametrize("item_id", _LIVE_ITEMS)
def test_live_read_is_local_done_gate_and_binds_no_hosted_ac(item_id: str) -> None:
    item = _items()[item_id]
    assert item.get("execution_scope") == "local_done_gate"
    # A bound item must run on the hosted runner, which refuses a local_done_gate scope.
    assert item.get("binds_ac") == []


@pytest.mark.parametrize("item_id", _LIVE_ITEMS)
def test_live_read_goes_through_lab_work_on_h201_at_head(item_id: str) -> None:
    command = _command(item_id)
    assert f"{_WRAPPER} lab-work run" in command
    assert "--bus-lane dev --host h201" in command
    assert "git rev-parse HEAD" in command
    assert "--window 15" in command
    assert not command.startswith(("docker ", "bash ", "curl ", "onex "))
    assert command.split(" -- ", 1)[1].split()[0] == "python3"


def test_live_reads_keep_their_predicates() -> None:
    consumer = _command("dod-omn26725-transition-topic-consumer-read")
    assert "omnibase-infra-redpanda" in consumer
    assert "onex.cmd.omnimarket.linear-ticket-write-requested.v1" in consumer
    transition = _command("dod-omn26725-transition-reaches-terminal")
    assert '"ticket","transition","OMN-26725","--state","Done"' in transition
    assert '"--bus-lane","dev"' in transition
    pins = _command("dod-omn26725-deploy-dev-pins-written")
    assert "product-clone-pin/pins.json" in pins
    assert "pinned_sha" in pins
    assert "DEPLOY_PROBE_HOST" not in pins
    env_read = _command("dod-omn26725-dev-runtime-env-read-back")
    assert "omninode-runtime" in env_read
    assert "/etc/onex/workspace-config" in env_read
    assert "ci_bus_lanes.yaml" in env_read
    refusal = _command("dod-omn26725-refusal-terminal-deployed")
    assert "omninode-runtime" in refusal
    assert "handler_linear_ticket_write" in refusal
    assert "done_write_refused" in refusal


def test_shape_item_carries_the_three_criteria_on_a_hosted_test() -> None:
    item = _items()[_SHAPE_ITEM]
    assert item.get("binds_ac") == ["AC1", "AC2", "AC3"]
    assert item.get("execution_scope") is None
    (check,) = item["checks"]
    assert check["check_type"] == "test_passes"
    assert "tests/ci/test_contract_omn26725_live_reads_shape.py" in check["check_value"]


def test_no_hosted_item_binds_a_criterion_to_a_live_read() -> None:
    for item_id in _LIVE_ITEMS:
        assert _items()[item_id].get("binds_ac") == []


def test_consumer_read_logs_in_to_the_broker_with_password_on_stdin() -> None:
    """The OMN-19513 shape: user via -e RPK_USER, password on stdin, never on argv."""
    consumer = _command("dod-omn26725-transition-topic-consumer-read")
    assert "RPK_USER=" in consumer
    assert "input=" in consumer
    assert "IFS= read -r RPK_PASS" in consumer
    assert "RPK_SASL_MECHANISM" in consumer
    assert "-X pass" not in consumer
    assert "pass=" not in consumer


def test_transition_calls_the_omnimarket_backed_onex() -> None:
    """The omnibase_infra wrapper has no ``ticket`` group; the omnimarket venv has it."""
    transition = _command("dod-omn26725-transition-reaches-terminal")
    assert 'OMNI_HOME"]+"/omnimarket/.venv/bin/onex"' in transition
    assert 'OMNI_HOME"]+"/omnibase_infra/scripts/onex"' not in transition


def test_transition_names_the_workspace_root_for_the_lane_declaration() -> None:
    """Without --omnibase-path the omnimarket CLI cannot read the lane declaration."""
    transition = _command("dod-omn26725-transition-reaches-terminal")
    assert '"--omnibase-path",os.environ["OMNI_HOME"]' in transition


def test_consumer_read_takes_the_broker_login_from_the_broker_container() -> None:
    """The lab-work worker holds no SASL variables; the broker container does."""
    consumer = _command("dod-omn26725-transition-topic-consumer-read")
    assert "DEV_KAFKA_SASL_USERNAME" in consumer
    assert "DEV_KAFKA_SASL_PASSWORD" in consumer
    assert "os.environ" not in consumer


def test_transition_unhides_the_ticket_command_group() -> None:
    """The ``ticket`` group is hidden from a worker env that lacks this variable."""
    transition = _command("dod-omn26725-transition-reaches-terminal")
    assert '"ONEX_CLI_SHOW_ALL_COMMANDS":"1"' in transition
