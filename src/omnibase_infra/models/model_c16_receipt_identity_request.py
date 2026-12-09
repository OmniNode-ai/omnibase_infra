# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to run the C16 receipt-identity check (OMN-26963)."""

from functools import partial

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.handlers._canary_gateway_setting import declared_gateway_url


class ModelC16ReceiptIdentityRequest(BaseModel):
    """Arguments of ``scripts/ci/c16_receipt_identity_probe.py``.

    A ``replay_path`` grades recorded observations. Without one the probe makes
    its live requests, so ``base_url``, ``credential_ref`` (a NAME, never a
    value), ``terminal_topic`` and ``runner_identity`` are required by the probe.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    probe_script: str = "scripts/ci/c16_receipt_identity_probe.py"
    replay_path: str = ""
    # Bound from the node contract's gateway setting; empty when the store sets none.
    base_url: str = Field(
        default_factory=partial(
            declared_gateway_url, "node_c16_receipt_identity_effect"
        )
    )
    credential_ref: str = ""
    terminal_topic: str = ""
    runner_identity: str = ""
    budget_seconds: float = 240.0
    record_path: str = ""
    timeout_seconds: float = Field(
        description="Seconds the probe process may run; the schedule sets it."
    )
