# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The frame of the consumer attach verdict node: wiring and records (OMN-28648)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from omnibase_infra.enums.enum_attach_reading import EnumAttachReading
from omnibase_infra.models.health.model_consumer_attach_verdict_compute_request import (
    ModelConsumerAttachVerdictComputeRequest,
)
from omnibase_infra.protocols.protocol_consumer_attach_verdict import (
    ProtocolConsumerAttachVerdict,
)

pytestmark = pytest.mark.unit

_NODE = (
    Path(__file__).parents[3]
    / "src/omnibase_infra/nodes/node_consumer_attach_verdict_compute"
)
_REQUEST = ModelConsumerAttachVerdictComputeRequest


def test_contract_names_a_handler_that_meets_the_protocol() -> None:
    contract = yaml.safe_load((_NODE / "contract.yaml").read_text(encoding="utf-8"))
    (entry,) = contract["handler_routing"]["handlers"]
    handler = getattr(
        importlib.import_module(entry["handler"]["module"]), entry["handler"]["name"]
    )()

    assert isinstance(handler, ProtocolConsumerAttachVerdict)


@pytest.mark.parametrize(
    "readings",
    [
        {"sync_reading": EnumAttachReading.FAILED},
        {"sync_failure": {"error_type": "E", "error_text": "t"}},
        {
            "broker_reading": EnumAttachReading.NOT_AVAILABLE,
            "broker_groups": ({"group": "g", "state": "STABLE"},),
        },
        {"deadline_reading": EnumAttachReading.ANSWERED},
    ],
)
def test_a_reading_that_does_not_fit_its_data_is_refused(
    readings: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        _REQUEST.model_validate(readings)


def test_the_empty_request_is_a_valid_request() -> None:
    assert _REQUEST().deadline_reading is EnumAttachReading.NOT_AVAILABLE
