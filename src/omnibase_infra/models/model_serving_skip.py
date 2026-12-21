# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A discovery skip that leaves a live topic without its consumer (OMN-28028)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class ModelServingSkip(BaseModel):
    """A contract the discovery gate skipped although it consumes an active topic.

    The gate skips a contract that publishes into a package domain the runtime
    does not activate. When that contract also consumes a topic in an active
    domain, the topic keeps its producers and loses its consumer: every record
    on it is refused with "No dispatcher found" and goes to the DLQ.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    skipped_contract: str = Field(..., description="The skipped contract's name")
    contract_path: Path = Field(..., description="The skipped contract.yaml")
    active_subscribe_topics: tuple[str, ...] = Field(
        ...,
        min_length=1,
        description="Topics in active domains the skipped contract consumes",
    )
