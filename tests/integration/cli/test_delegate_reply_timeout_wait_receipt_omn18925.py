# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A timed-out receipt, read by the command, says how long it waited (OMN-18925 AC15).

The receipt here is built with the real ``ModelSkillResult`` and
``ModelReceiptRuntimeSummary`` models, serialized as the receipt writer
serializes it, and read by the command's own ``_delegation_result``. The wait
is read from the serialized ``duration_ms``, so a renamed or dropped receipt
field fails this test.
"""

from __future__ import annotations

import uuid

import pytest

from omnibase_core.enums.enum_skill_result_status import EnumSkillResultStatus
from omnibase_core.models.dispatch.model_skill_result import ModelSkillResult
from omnibase_infra.cli import cli_delegate
from omnibase_infra.cli.cli_delegate import _delegation_result
from omnibase_infra.cli.delegate_terminal_resolver import DelegateReplyTimeoutError
from omnibase_infra.cli.model_receipt_runtime_summary import (
    ModelReceiptRuntimeSummary,
)
from omnibase_infra.runtime_identity import collect_runtime_identity

pytestmark = pytest.mark.integration


def test_timed_out_receipt_names_the_seconds_waited() -> None:
    receipt = ModelSkillResult[ModelReceiptRuntimeSummary](
        skill_name=cli_delegate.DELEGATE_NODE_NAME,
        node_name=cli_delegate.DELEGATE_NODE_NAME,
        status=EnumSkillResultStatus.FAILED,
        correlation_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        exit_code=1,
        duration_ms=300_000,
        result=ModelReceiptRuntimeSummary(
            workflow_result="timeout",
            exit_code=1,
            workflow=(
                "/site-packages/omnimarket/nodes/"
                "node_delegate_skill_orchestrator/contract.yaml"
            ),
            wire_correlation_id=uuid.uuid4(),
        ),
        result_model=(
            "omnibase_infra.cli.model_receipt_runtime_summary."
            "ModelReceiptRuntimeSummary"
        ),
        runtime_identity=collect_runtime_identity(config_source="test"),
    )

    with pytest.raises(DelegateReplyTimeoutError) as raised:
        _delegation_result(receipt.model_dump(mode="json"))

    assert "after waiting 300 s from the start of the run" in str(raised.value)
