# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Lab shadow roll: one named check and the evidence for its verdict (OMN-27565)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelLabShadowRollCheck(BaseModel):
    """One step of a shadow roll. Evidence is required on both verdicts.

    Field-for-field the shape the lab lane record carries, so the deploy
    agent writes it without a translation layer. A check with no evidence is
    indistinguishable from one that never ran.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, description="The step this check names.")
    ok: bool = Field(description="Whether the step passed.")
    evidence: str = Field(min_length=1, description="What was read or done.")

    def to_dict(self) -> dict[str, str | bool]:
        """The record's check shape, so the agent's record writer takes it as is."""
        return {"name": self.name, "ok": self.ok, "evidence": self.evidence}
