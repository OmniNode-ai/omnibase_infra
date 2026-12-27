# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Lab-pass gate token handler.

A delivery refused ANY_OF_UNMET is never re-run, though a later lab dev PASS
at that commit satisfies the any-of.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .model_lab_pass_gate_token_request import (
    ModelLabPassGateLaneRead,
    ModelLabPassGateTokenRequest,
)
from .model_lab_pass_gate_token_result import ModelLabPassGateTokenResult

if TYPE_CHECKING:
    from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory


def classify(read: ModelLabPassGateLaneRead) -> str:
    """The token one lane read earns: PASS, FAIL, INDETERMINATE, ABSENT or UNREADABLE."""
    if read.passed:
        return "PASS"
    if read.receipt is not None:
        if any(check.outcome == "fail" for check in read.receipt.checks):
            return "FAIL"
        return "INDETERMINATE"
    return "ABSENT" if read.kind == "absent" else "UNREADABLE"


class HandlerLabPassGateToken:
    @property
    def handler_type(self) -> EnumHandlerType:
        from omnibase_infra.enums import EnumHandlerType

        return EnumHandlerType.COMPUTE_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        from omnibase_infra.enums import EnumHandlerTypeCategory

        return EnumHandlerTypeCategory.COMPUTE

    def handle(
        self, request: ModelLabPassGateTokenRequest
    ) -> ModelLabPassGateTokenResult:
        lane_tokens = {
            read.lane: classify(read)
            for read in request.all_of
            + (request.any_of if request.exact_selection else ())
        }
        any_of_passed = not request.any_of or any(
            read.passed for read in request.any_of
        )
        any_of_failed = any(
            read.receipt is not None and classify(read) == "FAIL"
            for read in request.any_of
        )
        own_read_may_pass = (
            request.lab_dev_lane in request.any_of_lanes
            and request.delivered_sha == request.subject_sha
            and lane_tokens.get(request.lab_dev_lane)
            in {"PENDING", "ABSENT", "INDETERMINATE"}
            and not any_of_failed
        )
        any_of_unmet = (
            not any_of_passed and not request.exact_selection and not own_read_may_pass
        )
        refusals = [token for token in lane_tokens.values() if token != "PASS"]
        if any_of_unmet:
            refusals.append("ANY_OF_UNMET")
        if request.timed_out:
            refusals.append("TIMED_OUT")
        token = next(
            (
                candidate
                for candidate in (
                    "TIMED_OUT",
                    "FAIL",
                    "UNREADABLE",
                    "ANY_OF_UNMET",
                    "INDETERMINATE",
                    "ABSENT",
                    "PENDING",
                )
                if candidate in refusals
            ),
            "PASS",
        )
        return ModelLabPassGateTokenResult(token=token, lane_tokens=lane_tokens)
