# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One lab host's reading: the running runtime digest and its health status.

Ticket: OMN-27245
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelLabStableHostReading(BaseModel):
    """What one host reported.

    ``runtime_address`` is the address the settings store names for the host;
    ``health_status`` is the HTTP status of its health endpoint, ``0`` when it
    did not answer.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    host: str = Field(min_length=1)
    runtime_address: str = Field(min_length=1)
    digest: str = Field(min_length=1)
    health_status: int = Field(ge=0)
