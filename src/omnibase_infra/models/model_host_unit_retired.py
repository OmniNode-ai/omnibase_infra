# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One row of ``deploy/retired-host-units.yaml``: a host unit declared retired."""

from pydantic import BaseModel, ConfigDict, Field


class ModelHostUnitRetired(BaseModel):
    """A unit name and the hosts it is retired on; a unit not named here is never removed by the retire verb."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*\.(service|timer)$")
    hosts: tuple[str, ...] = Field(min_length=1)
    ticket: str = Field(pattern=r"^OMN-[0-9]+$")
    reason: str = Field(min_length=1)
