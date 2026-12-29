# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelAttachContractFacts (OMN-28648)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from omnibase_infra.runtime.auto_wiring.models import ModelAutoWiringManifest


class ModelAttachContractFacts(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    subscribe_topics: tuple[str, ...]
    plugin_managed: bool = False
    has_handler_routing: bool = True

    @classmethod
    def from_manifest(
        cls, manifest: ModelAutoWiringManifest
    ) -> tuple[ModelAttachContractFacts, ...]:
        """The facts of every contract of ``manifest``, as they are declared."""
        return tuple(
            cls(
                name=contract.name,
                subscribe_topics=contract.event_bus.subscribe_topics
                if contract.event_bus
                else (),
                plugin_managed=bool(
                    contract.event_bus and contract.event_bus.plugin_managed
                ),
                has_handler_routing=contract.handler_routing is not None,
            )
            for contract in manifest.contracts
        )
