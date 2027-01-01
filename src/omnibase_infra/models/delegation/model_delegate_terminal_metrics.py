# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The metrics block of a delegation terminal, narrowed to what is written (OMN-18569).

Only the fields the customer artifacts actually carry are mirrored. Widening this
means a customer-visible field was added on purpose, which is the right size of
decision for a receipt.

.. versionadded:: OMN-18569
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["ModelDelegateTerminalMetrics"]


class ModelDelegateTerminalMetrics(BaseModel):
    """What a delegation run cost, as recorded on its terminal."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    cost_usd: float | None = Field(default=None)
    cost_savings_usd: float | None = Field(default=None)
    #: False when the run says that ``cost_usd`` was not measured (OMN-26688).
    cost_measured: bool | None = Field(default=None)
