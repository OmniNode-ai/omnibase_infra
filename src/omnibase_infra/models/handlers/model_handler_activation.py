# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The ``activation`` block of a handler contract (OMN-18975).

Only an ``optional`` handler with an unset or empty ``required_env`` variable is
skipped. A handler whose variables are set is loaded, so a failure to start is
still reported. The environment is read through the overlay package.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.runtime.overlay.contract_env_ref import expand_contract_env_refs

logger = logging.getLogger(__name__)


class ModelHandlerActivation(BaseModel):
    """When a handler named by a contract is loaded."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    optional: bool = False
    required_env: tuple[str, ...] = Field(default_factory=tuple)

    @classmethod
    def from_contract(cls, contract: Mapping[str, object]) -> ModelHandlerActivation:
        """Read the block from a parsed contract; no block means always load."""
        return cls.model_validate(contract.get("activation") or {})

    def skips(self, handler_type: str) -> bool:
        """Return whether ``handler_type`` is skipped, and log why."""
        if not self.optional:
            return False
        missing = [
            name
            for name in self.required_env
            if not expand_contract_env_refs(f"${{env.{name}}}")
        ]
        if missing:
            logger.info(
                "Handler '%s' skipped (optional, required_env not set: %s)",
                handler_type,
                ", ".join(missing),
            )
        return bool(missing)


__all__: list[str] = ["ModelHandlerActivation"]
