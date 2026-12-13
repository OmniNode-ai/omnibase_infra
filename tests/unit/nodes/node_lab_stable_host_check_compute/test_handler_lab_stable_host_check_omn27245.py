# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27245 first slice: two lab hosts run the pinned runtime digest and both answer.

The handler judges readings taken from each host (the digest of the running
runtime image, the health status at the address the settings store names)
against the committed pin. One host off the pin, one that does not answer, or
fewer answering hosts than the request requires, is not ok.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.handlers.handler_lab_stable_host_check.handler import (
    HandlerLabStableHostCheck,
)
from omnibase_infra.models.lab_stable import ModelLabStablePin
from omnibase_infra.models.lab_stable.model_lab_stable_host_check_request import (
    ModelLabStableHostCheckRequest,
)
from omnibase_infra.models.lab_stable.model_lab_stable_host_reading import (
    ModelLabStableHostReading,
)

pytestmark = pytest.mark.unit

PIN_PATH = (
    Path(__file__).resolve().parents[4] / "config" / "lab" / "lab-stable-pin.yaml"
)
OTHER = "sha256:" + "f" * 64


def _pin() -> ModelLabStablePin:
    return ModelLabStablePin.model_validate(yaml.safe_load(PIN_PATH.read_text()))


def _pinned_digest() -> str:
    return next(i for i in _pin().images if i.name == "omninode-runtime").current.digest


def _reading(host: str, digest: str | None = None, status: int = 200) -> Any:
    return ModelLabStableHostReading(
        host=host,
        runtime_address=f"http://{host}:8085",
        digest=digest or _pinned_digest(),
        health_status=status,
    )


def _check(*readings: Any, min_answering: int = 2) -> Any:
    request = ModelLabStableHostCheckRequest(
        pin=_pin(), readings=tuple(readings), min_answering_hosts=min_answering
    )
    return HandlerLabStableHostCheck().handle(request)


def test_two_hosts_on_the_pin_and_healthy_is_ok() -> None:
    result = _check(_reading("host-a"), _reading("host-b"))
    assert result.ok is True
    assert [v.state for v in result.verdicts] == ["ok", "ok"]


def test_one_host_on_a_different_digest_is_drift_and_not_ok() -> None:
    result = _check(_reading("host-a"), _reading("host-b", digest=OTHER))
    assert result.ok is False
    assert {v.host: v.state for v in result.verdicts} == {
        "host-a": "ok",
        "host-b": "drift",
    }


def test_one_host_that_does_not_answer_is_unhealthy_and_not_ok() -> None:
    result = _check(_reading("host-a"), _reading("host-b", status=0))
    assert result.ok is False
    assert {v.host: v.state for v in result.verdicts}["host-b"] == "unhealthy"


def test_a_single_reading_does_not_satisfy_two_hosts() -> None:
    result = _check(_reading("host-a"))
    assert result.ok is False


def test_drift_outranks_unhealthy_so_a_wrong_digest_is_never_called_down() -> None:
    result = _check(_reading("host-a"), _reading("host-b", digest=OTHER, status=503))
    assert {v.host: v.state for v in result.verdicts}["host-b"] == "drift"


def test_the_pin_must_name_the_runtime_image() -> None:
    request = ModelLabStableHostCheckRequest(
        pin=_pin(),
        readings=(_reading("host-a"),),
        min_answering_hosts=1,
        pinned_image="not-an-image",
    )
    with pytest.raises(ValueError, match="not-an-image"):
        HandlerLabStableHostCheck().handle(request)
