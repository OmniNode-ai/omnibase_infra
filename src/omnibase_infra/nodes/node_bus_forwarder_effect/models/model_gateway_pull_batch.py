# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The 200 answer of the cloud batch-pull route (OMN-27600)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.nodes.node_bus_forwarder_effect.models.model_gateway_pull_record import (
    ModelGatewayPullRecord,
)


class ModelGatewayPullBatch(BaseModel):
    """Records after the cursor that was sent, and the cursor that confirms them."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    records: tuple[ModelGatewayPullRecord, ...]
    next_cursor: str = Field(min_length=1)


__all__ = ["ModelGatewayPullBatch"]
