# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The handler the node's contract names, loaded as the contract says, grades readings (OMN-28648)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import yaml

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.protocols.protocol_consumer_attach_verdict import (
    ProtocolConsumerAttachVerdict,
)

_CONTRACT = (
    Path(__file__).parents[4]
    / "src/omnibase_infra/nodes/node_consumer_attach_verdict_compute/contract.yaml"
)


def _declared(entry: dict[str, str]) -> type:
    return getattr(importlib.import_module(entry["module"]), entry["name"])


def test_declared_handler_is_pure_compute() -> None:
    contract = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    (route,) = contract["handler_routing"]["handlers"]
    handler = _declared(route["handler"])()

    assert handler.handler_type is EnumHandlerType.COMPUTE_HANDLER
    assert handler.handler_category is EnumHandlerTypeCategory.COMPUTE


@pytest.mark.asyncio
async def test_the_declared_handler_grades_the_declared_request() -> None:
    contract = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    (route,) = contract["handler_routing"]["handlers"]
    handler = _declared(route["handler"])()
    request = _declared(route["input_model"]).model_validate(
        {
            "expected_groups": (
                {
                    "contract": "lost",
                    "topic": "topic-lost",
                    "base_group": "base-lost",
                    "effective_group": "group-lost",
                },
            ),
        }
    )

    assert isinstance(handler, ProtocolConsumerAttachVerdict)
    result = handler.handle(request)
    verdict = result.grade_consumer_attach

    assert isinstance(result, _declared(contract["output_model"]))
    assert verdict.grade.value == "DEGRADED"
    assert verdict.gate.ready is True
    assert "topic-lost" in " ".join(d.detail for d in verdict.dimensions)


def test_the_declared_handler_stands_under_a_compute_contract() -> None:
    """The nearest contract above the handler's file is the one the I/O check reads."""
    contract = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    (route,) = contract["handler_routing"]["handlers"]
    module = importlib.import_module(route["handler"]["module"])
    assert module.__file__ is not None

    nearest = next(
        parent / "contract.yaml"
        for parent in Path(module.__file__).parents
        if (parent / "contract.yaml").is_file()
    )

    declared = yaml.safe_load(nearest.read_text(encoding="utf-8"))
    assert declared["descriptor"]["node_archetype"] == "compute", nearest
