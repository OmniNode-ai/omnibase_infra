# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28045: one runner pool's memory default and measured need, in the ``runtime_resources`` shape."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.model_runner_memory_quantity import ModelRunnerMemoryQuantity


class ModelRunnerMemoryContainer(BaseModel):
    """``limits.memory`` is the default cap of each runner container; ``need.memory`` is what was measured."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    limits: ModelRunnerMemoryQuantity
    need: ModelRunnerMemoryQuantity

    @property
    def limit_bytes(self) -> int:
        return self.limits.bytes

    @property
    def need_bytes(self) -> int:
        return self.need.bytes

    @property
    def compose_limit(self) -> str:
        """``14Gi`` is ``14g`` to Compose; ``6554Mi`` is ``6554m``."""
        return self.limits.memory[:-2] + self.limits.memory[-2].lower()
