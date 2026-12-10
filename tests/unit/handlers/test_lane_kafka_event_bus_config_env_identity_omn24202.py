# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""lane_event_bus_config takes the process SASL identity when no stored one exists (OMN-24202)."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.cli.model_delegate_lane_selection import ModelDelegateLaneSelection
from omnibase_infra.handlers.lane_kafka_event_bus_config import lane_event_bus_config

pytestmark = pytest.mark.unit

_USER = "KAFKA_SASL_USERNAME"
_PASS = "KAFKA_SASL_" + "PASSWORD"
_VALUE = "lab-" + "token"


def _selection(protocol: str = "SASL_PLAINTEXT") -> ModelDelegateLaneSelection:
    return ModelDelegateLaneSelection(
        lane="dev",
        bootstrap_servers="broker:9092",
        security_protocol=protocol,
        sasl_mechanism="SCRAM-SHA-512" if protocol.startswith("SASL_") else None,
        declared_in=Path("/lane.yaml"),
    )


def test_process_env_identity_used_when_no_stored_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(_USER, "lab-principal")
    monkeypatch.setenv(_PASS, _VALUE)
    config = lane_event_bus_config(_selection(), None)
    assert config.sasl_plain_username == "lab-principal"
    assert config.sasl_plain_password == _VALUE
    assert config.sasl_mechanism == "SCRAM-SHA-512"


def test_missing_identity_is_named_not_the_sasl_library_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(_USER, raising=False)
    monkeypatch.delenv(_PASS, raising=False)
    with pytest.raises(Exception) as caught:
        lane_event_bus_config(_selection(), None)
    text = str(caught.value)
    assert _USER in text
    assert _PASS in text
    assert _VALUE not in text


def test_non_sasl_lane_needs_no_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_USER, raising=False)
    monkeypatch.delenv(_PASS, raising=False)
    config = lane_event_bus_config(_selection("PLAINTEXT"), None)
    assert config.sasl_plain_username is None
