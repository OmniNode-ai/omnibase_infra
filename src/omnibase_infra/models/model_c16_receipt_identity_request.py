# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to run the C16 receipt-identity check (OMN-26963)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelC16ReceiptIdentityRequest(BaseModel):
    """Arguments of ``scripts/ci/c16_receipt_identity_probe.py``.

    A ``replay_path`` grades recorded observations. Without one the probe makes
    its live requests, so ``base_url``, ``credential_env_name`` (a NAME, never a
    value), ``terminal_topic`` and ``runner_identity`` are required by the probe.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    probe_script: str = "scripts/ci/c16_receipt_identity_probe.py"
    replay_path: str = ""
    base_url: str = ""
    credential_env_name: str = ""
    terminal_topic: str = ""
    runner_identity: str = ""
    budget_seconds: float = 240.0
    record_path: str = ""
    timeout_seconds: float = Field(
        description="Seconds the probe process may run; the schedule sets it."
    )
