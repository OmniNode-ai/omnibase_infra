# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request: the pin and the readings of every lab host.

Ticket: OMN-27245
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.lab_stable import ModelLabStablePin
from omnibase_infra.models.lab_stable.model_lab_stable_host_reading import (
    ModelLabStableHostReading,
)


class ModelLabStableHostCheckRequest(BaseModel):
    """The pin, one reading per host, and how many hosts must answer."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    pin: ModelLabStablePin
    readings: tuple[ModelLabStableHostReading, ...]
    min_answering_hosts: int = Field(ge=1)
    pinned_image: str = Field(default="omninode-runtime", min_length=1)
