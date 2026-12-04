# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Provision the deregistration topic the omnibase_core registration mixin publishes.

``CONTRACT_DEREGISTERED_EVENT`` has four segments, so no contract or topic
manifest can declare it (the extractor skips it) and the contract-first
provisioner never creates it. A consumer started on an absent topic times out,
which crash-looped the runtime. The kernel creates the topic before it subscribes.
"""

from __future__ import annotations

from uuid import UUID

from omnibase_core.models.events.contract_registration import (
    CONTRACT_DEREGISTERED_EVENT,
)


async def provision_deregistered_topic(
    provisioner: object | None, correlation_id: UUID
) -> str:
    """Create the topic when a provisioner exists; return its name either way."""
    ensure = getattr(provisioner, "ensure_topic_exists", None)
    if callable(ensure):
        await ensure(CONTRACT_DEREGISTERED_EVENT, correlation_id=correlation_id)
    return CONTRACT_DEREGISTERED_EVENT
