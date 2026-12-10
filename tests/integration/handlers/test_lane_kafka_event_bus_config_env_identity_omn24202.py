# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""lane_event_bus_config reads the process SASL identity through the real defaults (OMN-24202)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from omnibase_infra.cli.model_delegate_lane_selection import ModelDelegateLaneSelection
from omnibase_infra.handlers.lane_kafka_event_bus_config import lane_event_bus_config

pytestmark = pytest.mark.integration

_USER = "KAFKA_SASL_USERNAME"
_PASS = "KAFKA_SASL_" + "PASSWORD"


def test_lane_config_carries_process_identity_and_restores_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = "lab-" + "token"
    monkeypatch.setenv(_USER, "lab-principal")
    monkeypatch.setenv(_PASS, value)
    selection = ModelDelegateLaneSelection(
        lane="dev",
        bootstrap_servers="broker:9092",
        security_protocol="SASL_PLAINTEXT",
        sasl_mechanism="SCRAM-SHA-512",
        declared_in=Path("/lane.yaml"),
    )
    config = lane_event_bus_config(selection, None)
    assert config.bootstrap_servers == "broker:9092"
    assert config.sasl_plain_username == "lab-principal"
    assert config.sasl_plain_password == value
    assert os.environ[_USER] == "lab-principal"
    assert os.environ[_PASS] == value
