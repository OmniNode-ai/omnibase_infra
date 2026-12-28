# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The handler the node's contract names, loaded as the contract says, grades readings (OMN-28648)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import yaml

from omnibase_infra.protocols.protocol_consumer_attach_verdict import (
    ProtocolConsumerAttachVerdict,
)

_CONTRACT = (
    Path(__file__).parents[4]
    / "src/omnibase_infra/nodes/node_consumer_attach_verdict_compute/contract.yaml"
)


def _declared(entry: dict[str, str]) -> type:
    return getattr(importlib.import_module(entry["module"]), entry["name"])


@pytest.mark.asyncio
async def test_the_declared_handler_grades_the_declared_request() -> None:
    contract = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    (route,) = contract["handler_routing"]["handlers"]
    handler = _declared(route["handler"])()
    request = _declared(route["input_model"]).model_validate(
        {
            "expected_groups": (
                {
                    "contract_name": "lost",
                    "topic": "topic-lost",
                    "base_group_id": "base-lost",
                    "effective_group_id": "group-lost",
                },
            ),
        }
    )

    assert isinstance(handler, ProtocolConsumerAttachVerdict)
    verdict = await handler.grade(request)

    assert isinstance(handler.handle(request), _declared(contract["output_model"]))
    assert verdict.grade.value == "DEGRADED"
    assert verdict.gate.ready is True
    assert "topic-lost" in " ".join(d.detail for d in verdict.dimensions)
