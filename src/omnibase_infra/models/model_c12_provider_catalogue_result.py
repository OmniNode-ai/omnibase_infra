# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Verdict of the C12 provider-catalogue check (OMN-26963)."""

from pydantic import BaseModel, ConfigDict


class ModelC12ProviderCatalogueResult(BaseModel):
    """Verdict pass, fail or could_not_run; only pass is success."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    success: bool
    outcome: str
    detail: str = ""
    failures: tuple[str, ...] = ()
    error_message: str | None = None
