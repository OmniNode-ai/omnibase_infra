# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The three readers and the settings one C28 lane check takes from the runtime's container (OMN-28024)."""

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.model_c28_lane_settings import ModelC28LaneSettings
from omnibase_infra.protocols.protocol_c28_bus_reader import ProtocolC28BusReader
from omnibase_infra.protocols.protocol_c28_exposure_reader import (
    ProtocolC28ExposureReader,
)
from omnibase_infra.protocols.protocol_c28_live_groups_reader import (
    ProtocolC28LiveGroupsReader,
)


class ModelC28LaneReaders(BaseModel):
    """The bus, the HTTP client and the database reader of one lane check."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    bus: ProtocolC28BusReader
    exposure: ProtocolC28ExposureReader
    groups: ProtocolC28LiveGroupsReader
    settings: ModelC28LaneSettings
