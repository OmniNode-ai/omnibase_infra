# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""When repeated send failures degrade a bus, as the settings store holds it (OMN-28731)."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from omnibase_infra.models.event_bus.model_stored_bus_setting import (
    ModelStoredBusSetting,
)

__all__ = ["ModelPublishFailureLimitSetting"]


class ModelPublishFailureLimitSetting(ModelStoredBusSetting):
    """The settings store record ``runtime_publish_failure_limit``."""

    overlay_id: ClassVar[str] = "runtime_publish_failure_limit"
    unread_event: ClassVar[str] = "publish_failure_limit_setting_unread"

    degraded_after: int = Field(
        default=3,
        ge=1,
        description="Failed sends in a row on one topic that degrade the bus.",
    )
