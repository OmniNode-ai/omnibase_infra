# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One pure C28 bus lane clause expectation and its evidence (OMN-28024)."""

from pydantic import BaseModel, ConfigDict


class ModelC28LaneCheck(BaseModel):
    """Every failing check becomes one reason of the lane's grade."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    clause: str
    ok: bool
    evidence: str
