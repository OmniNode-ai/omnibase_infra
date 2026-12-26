# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The idle listener's restart bound, as the settings store holds it (OMN-19355)."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from omnibase_infra.models.event_bus.model_stored_bus_setting import (
    ModelStoredBusSetting,
)

__all__ = ["ModelConsumerIdleBoundSetting"]


class ModelConsumerIdleBoundSetting(ModelStoredBusSetting):
    """The settings store record ``runtime_consumer_idle_bound``."""

    overlay_id: ClassVar[str] = "runtime_consumer_idle_bound"
    unread_event: ClassVar[str] = "consumer_idle_bound_unread"

    idle_seconds: float = Field(..., gt=0.0)
