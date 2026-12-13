# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Result: every host's verdict and whether the set is ok.

Ticket: OMN-27245
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.lab_stable.model_lab_stable_host_verdict import (
    ModelLabStableHostVerdict,
)


class ModelLabStableHostCheckResult(BaseModel):
    """``ok`` only when every host is ok and enough hosts answered."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    verdicts: tuple[ModelLabStableHostVerdict, ...]
    ok: bool
