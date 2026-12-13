# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27245 integration: the host check node's contract routes to the handler.

Loads the node contract and the committed lab stable pin from disk, then runs
the handler the contract names on readings for two hosts: both on the pin is
ok, one on another digest is drift.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.models.lab_stable import ModelLabStablePin
from omnibase_infra.models.lab_stable.model_lab_stable_host_check_request import (
    ModelLabStableHostCheckRequest,
)
from omnibase_infra.models.lab_stable.model_lab_stable_host_reading import (
    ModelLabStableHostReading,
)

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = (
    ROOT / "src/omnibase_infra/nodes/node_lab_stable_host_check_compute/contract.yaml"
)
PIN = ROOT / "config" / "lab" / "lab-stable-pin.yaml"


def _handler_class() -> type:
    contract = yaml.safe_load(CONTRACT.read_text())
    entry = contract["handler_routing"]["handlers"][0]["handler"]
    module = importlib.import_module(entry["module"])
    return getattr(module, entry["name"])


def _readings(second_digest: str | None) -> tuple[ModelLabStableHostReading, ...]:
    pin = ModelLabStablePin.model_validate(yaml.safe_load(PIN.read_text()))
    pinned = next(i for i in pin.images if i.name == "omninode-runtime").current.digest
    return tuple(
        ModelLabStableHostReading(
            host=host,
            runtime_address=f"http://{host}:8085",
            digest=digest,
            health_status=200,
        )
        for host, digest in (("host-a", pinned), ("host-b", second_digest or pinned))
    )


def _run(second_digest: str | None) -> Any:
    pin = ModelLabStablePin.model_validate(yaml.safe_load(PIN.read_text()))
    request = ModelLabStableHostCheckRequest(
        pin=pin, readings=_readings(second_digest), min_answering_hosts=2
    )
    return _handler_class()().handle(request)


def test_contract_routed_handler_accepts_hosts_on_the_pin() -> None:
    assert _run(None).ok is True


def test_contract_routed_handler_blocks_a_drifted_host() -> None:
    result = _run("sha256:" + "f" * 64)
    assert result.ok is False
    assert result.verdicts[1].state == "drift"
