# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The declared partition count of a topic and the most any topic may have (OMN-26724)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelTopicPartitions(BaseModel):
    """What a new topic gets when its contract names no count, and the ceiling per topic.

    Declared in ``contracts/services/runtime_policy.contract.yaml``. The provisioner's
    default constant is pinned to ``default`` by ``tests/ci``; a contract topic above
    ``ceiling`` and a broker topic above it both fail a check.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    default: int = Field(ge=1)
    ceiling: int = Field(ge=1)

    @model_validator(mode="after")
    def _default_is_within_ceiling(self) -> ModelTopicPartitions:
        if self.default > self.ceiling:
            raise ValueError(
                f"topic_partitions.default {self.default} is above the ceiling "
                f"{self.ceiling}"
            )
        return self
