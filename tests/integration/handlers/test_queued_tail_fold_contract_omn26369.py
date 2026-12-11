# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The on-disk node contract routes the tail fold to its handler (OMN-26369)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.integration

CONTRACT = (
    Path(__file__).resolve().parents[3]
    / "src/omnibase_infra/nodes/node_queued_request_priority_compute/contract.yaml"
)


def test_contract_binds_the_tail_fold_operation_to_the_handler() -> None:
    contract = yaml.safe_load(CONTRACT.read_text())
    handlers = contract["handler_routing"]["handlers"]
    folds = [
        h["handler"]
        for h in handlers
        if h.get("operation") == "queued_request.fold_tail"
    ]
    assert len(folds) == 1
    assert folds[0]["name"] == "HandlerQueuedTailFold"
    assert folds[0]["module"].endswith("handler_queued_tail_fold")
