# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to run the C11 negative-paths check (OMN-26963)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelC11NegativePathsRequest(BaseModel):
    """Arguments of ``scripts/ci/c11_negative_paths_probe.py``.

    A ``replay_path`` grades recorded observations. Without one the probe makes
    its live requests, so ``base_url``, ``credential_ref`` (a NAME, never a
    value) and ``other_tenant_slug`` are required by the probe.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    probe_script: str = "scripts/ci/c11_negative_paths_probe.py"
    replay_path: str = ""
    base_url: str = ""
    credential_ref: str = ""
    other_tenant_slug: str = ""
    request_timeout_seconds: float = Field(
        description="Seconds one probe request may take; the schedule sets it."
    )
    record_path: str = ""
    timeout_seconds: float = Field(
        description="Seconds the probe process may run; the schedule sets it."
    )
