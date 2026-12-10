# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The lab run that read an operator request's terminal event is recorded whole (OMN-26718, AC3).

``docs/readbacks/OMN-26718_ac3_lab_proof.yaml`` records one operator-path request published
to a throwaway deploy agent, its terminal event on the bus, and the unsigned and wrongly
signed requests the agent refused. These tests hold the readback to that shape: the
terminal event answers the request it names, the refused requests produced no completed
event, and the record carries no credential.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = [pytest.mark.unit]

_REPO = Path(__file__).resolve().parents[3]
_READBACK = _REPO / "docs" / "readbacks" / "OMN-26718_ac3_lab_proof.yaml"
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_LONG_HEX = re.compile(r"[0-9a-f]{64}")


def _readback() -> dict[str, Any]:
    loaded = yaml.safe_load(_READBACK.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def test_good_request_is_answered_by_its_own_terminal_event() -> None:
    good = _readback()["known_good"]
    assert _UUID.fullmatch(good["correlation_id"])
    assert good["terminal_event_correlation_id"] == good["correlation_id"]
    assert good["terminal_topic"] == "onex.evt.deploy.rebuild-completed.v1"
    assert good["accepted"] is True
    assert good["requested_by"].startswith("operator")
    assert 0 <= good["seconds_from_publish_to_terminal_event"] <= 60


def test_unsigned_and_wrongly_signed_requests_are_refused_without_a_completed_event() -> (
    None
):
    record = _readback()
    bad = record["known_bad"]
    assert {entry["signature"] for entry in bad} == {
        "signed with a different secret",
        "absent",
    }
    for entry in bad:
        assert entry["accepted"] is False
        assert entry["rejection_reason"] == "invalid_signature"
        assert entry["terminal_topic"] == "onex.evt.deploy.rebuild-rejected.v1"
        assert entry["correlation_id"] != record["known_good"]["correlation_id"]
    # Only the good request's event is on the completed topic after both bad ones.
    assert record["completed_topic_events_after_both_bad_requests"] == 1


def test_run_was_a_throwaway_instance_and_was_torn_down() -> None:
    record = _readback()
    assert record["host"] == "h051"
    assert re.fullmatch(r"[0-9a-f]{40}", record["code_revision"])
    teardown = record["teardown"]
    assert teardown["agent_process_stopped"] is True
    assert teardown["redpanda_container_removed"] is True
    assert teardown["secrets_shredded"] is True
    assert teardown["shared_dev_and_stability_agents_touched"] is False


def test_readback_holds_no_credential() -> None:
    text = _READBACK.read_text(encoding="utf-8")
    assert not _LONG_HEX.search(text)
    assert "_signature:" not in text
