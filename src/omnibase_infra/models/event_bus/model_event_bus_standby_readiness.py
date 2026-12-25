# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Event bus readiness that names the topics a group peer serves (OMN-28296)."""

from __future__ import annotations

from pydantic import Field

from omnibase_infra.event_bus.models import ModelEventBusReadiness


class ModelEventBusStandbyReadiness(ModelEventBusReadiness):
    """Readiness of a bus that may stand by for another member of its groups.

    ``assignments`` stays what this process holds. A topic in
    ``peer_served_topics`` counts towards ``required_topics_ready`` although
    this process holds no partition of it.
    """

    peer_served_topics: tuple[str, ...] = Field(
        default_factory=tuple,
        description=(
            "Required topics this process holds no partition of because another "
            "live member of the same consumer group holds them (standby)."
        ),
    )


__all__ = ["ModelEventBusStandbyReadiness"]
