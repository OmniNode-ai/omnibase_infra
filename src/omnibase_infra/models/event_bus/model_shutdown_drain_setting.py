# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The bound of the shutdown drain, as the settings store holds it (OMN-27109)."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from omnibase_infra.models.event_bus.model_stored_bus_setting import (
    ModelStoredBusSetting,
)

__all__ = ["ModelShutdownDrainSetting"]


class ModelShutdownDrainSetting(ModelStoredBusSetting):
    """The settings store record ``runtime_shutdown_drain``."""

    overlay_id: ClassVar[str] = "runtime_shutdown_drain"
    unread_event: ClassVar[str] = "shutdown_drain_setting_unread"

    drain_seconds: float = Field(..., ge=0.0, le=300.0)
