# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Lab shadow roll: what one roll found and did (OMN-27565)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.model_lab_shadow_roll_check import ModelLabShadowRollCheck


class ModelLabShadowRollResult(BaseModel):
    """The checks of one roll, in the order the steps ran.

    ``passed`` is true only when every check passed; a roll that stopped at its
    first failure carries that failing check last.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    sha: str
    started_at: str = Field(description="UTC ISO-8601 start of the roll.")
    checks: tuple[ModelLabShadowRollCheck, ...] = Field(min_length=1)

    @property
    def passed(self) -> bool:
        return all(check.ok for check in self.checks)
