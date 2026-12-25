# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28045: each CI runner pool's container memory, from the node contract and overridable in the settings store."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from omnibase_infra.models.model_runner_memory_container import (
    ModelRunnerMemoryContainer,
)

_CONTRACT = (
    Path(__file__).resolve().parents[1]
    / "nodes"
    / "node_runner_image_roll"
    / "contract.yaml"
)
_PREFIX = "RUNNER_MEM_LIMIT_"


class ModelRunnerMemoryPolicy(BaseModel):
    """The ``runtime_resources`` block of ``node_runner_image_roll``: one entry per runner pool.

    Operator ruling 2026-12-21T12:03:22Z: a resource limit is a contract default, overridable in the settings store
    and rendered, never a literal. A pool's Compose file names ``RUNNER_MEM_LIMIT_<POOL>``; every compose command of
    that pool starts with :meth:`env_prefix`, which reads that name from the store and exports the contract default
    when the store holds nothing. A value the environment already sets is kept.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    containers: dict[str, ModelRunnerMemoryContainer] = Field(min_length=1)

    @model_validator(mode="after")
    def _limits_cover_needs(self) -> ModelRunnerMemoryPolicy:
        low = sorted(
            pool
            for pool, block in self.containers.items()
            if block.limit_bytes < block.need_bytes
        )
        if low:
            raise ValueError(f"{low}: the memory limit is below the measured need")
        return self

    @classmethod
    def from_contract(cls) -> ModelRunnerMemoryPolicy:
        return _load()

    @staticmethod
    def variable(pool: str) -> str:
        """The Compose variable and settings store name of ``pool``."""
        return _PREFIX + pool.upper().replace("-", "_")

    def defaults(self) -> dict[str, str]:
        """Variable name -> the contract default spelled as a Compose size."""
        return {
            self.variable(pool): block.compose_limit
            for pool, block in self.containers.items()
        }

    def env_prefix(
        self,
        compose_text: str,
        store_read_fragment: Callable[[tuple[str, ...]], str],
    ) -> str:
        """The store read and default export for every pool variable ``compose_text`` names; empty for none."""
        prefix = ""
        for name, default in self.defaults().items():
            if f"${{{name}:" in compose_text:
                prefix += store_read_fragment((name,))
                prefix += f'export {name}="${{{name}:-{default}}}"; '
        return prefix


@cache
def _load() -> ModelRunnerMemoryPolicy:
    document = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    return ModelRunnerMemoryPolicy.model_validate(document["runtime_resources"])
