# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One open active-work item: a ledger CLAIM no TERMINAL has closed (OMN-21090)."""

from pydantic import BaseModel, ConfigDict


class ModelActiveWorkItem(BaseModel):
    """Lane, ticket and the next step the CLAIM row states (empty when it states none)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    stamp: str
    lane: str
    ticket: str
    next_step: str
