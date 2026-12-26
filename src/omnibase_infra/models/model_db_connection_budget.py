# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The database connection budget, refused when it does not fit (OMN-19415)."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from omnibase_infra.enums import EnumInfraTransportType
from omnibase_infra.errors import ModelInfraErrorContext, ProtocolConfigurationError


class ModelDbServiceConnections(BaseModel):
    """One service's stored limit and the copies a rollout runs at once."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    service: str = Field(..., min_length=1)
    max_connections: int = Field(..., ge=1)
    rollout_copies: int = Field(..., ge=1, description="Old and new copies together")


class ModelDbConnectionBudget(BaseModel):
    """Every service's limit over its rollout copies, held against the server."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    server_max_connections: int = Field(..., ge=1)
    reserved_connections: int = Field(..., ge=0)
    services: tuple[ModelDbServiceConnections, ...] = Field(..., min_length=1)

    @property
    def total_connections(self) -> int:
        """The sum over every rollout copy."""
        return sum(s.max_connections * s.rollout_copies for s in self.services)

    @model_validator(mode="after")
    def _refuse_when_it_does_not_fit(self) -> Self:
        available = self.server_max_connections - self.reserved_connections
        if self.total_connections <= available:
            return self
        context = ModelInfraErrorContext.with_correlation(
            transport_type=EnumInfraTransportType.DATABASE,
            operation="check_db_connection_budget",
        )
        raise ProtocolConfigurationError(
            f"connection limits do not fit: sum {self.total_connections} over every "
            f"rollout copy, server limit {self.server_max_connections} with "
            f"{self.reserved_connections} reserved",
            context=context,
        )
