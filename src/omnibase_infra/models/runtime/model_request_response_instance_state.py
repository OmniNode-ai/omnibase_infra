# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Mutable state and correlation metadata for one request-response route."""

from __future__ import annotations

import asyncio
import logging
from uuid import UUID, uuid4

from aiokafka import AIOKafkaConsumer
from pydantic import BaseModel, ConfigDict, Field

from omnibase_core.models.contracts.subcontracts import ModelCorrelationConfig

logger = logging.getLogger(__name__)


class ModelRequestResponseInstanceState(BaseModel):
    """Internal state for a single request-response instance.

    Tracks pending requests, consumer task, and consumer instance for
    a configured request-response pattern.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str
    request_topic: str
    completed_topic: str
    failed_topic: str
    timeout_seconds: int
    correlation_config: ModelCorrelationConfig
    consumer_group: str
    pending: dict[str, asyncio.Future[dict[str, object]]] = Field(default_factory=dict)
    pending_tenants: dict[str, str] = Field(default_factory=dict)
    consumer: AIOKafkaConsumer | None = None
    consumer_task: asyncio.Task[None] | None = None

    @staticmethod
    def extract_correlation_id(
        data: dict[str, object],
        config: ModelCorrelationConfig,
    ) -> UUID | None:
        """Extract correlation ID from response data based on configuration.

        Args:
            data: Response data dictionary.
            config: Correlation configuration specifying location and field.

        Returns:
            Correlation ID as UUID if found, None otherwise.
        """
        value: object | None = None

        if config.location == "body":
            value = data.get(config.field)
        elif config.location == "headers":
            # Headers would be in message headers, not body
            # For now, we only support body location
            logger.warning(
                "Header-based correlation not implemented, falling back to body"
            )
            value = data.get(config.field)

        if value is None:
            return None

        # Parse to UUID - correlation IDs are always UUIDs
        try:
            return UUID(str(value))
        except ValueError:
            logger.warning(
                "Invalid correlation_id format (not a UUID): %s",
                value,
            )
            return None

    @staticmethod
    def ensure_correlation_id(
        payload: dict[str, object],
        config: ModelCorrelationConfig,
    ) -> UUID:
        """Ensure correlation_id exists in payload, injecting if missing.

        Args:
            payload: Request payload dictionary. Modified in place.
            config: Correlation configuration.

        Returns:
            The correlation ID as UUID (existing parsed or newly generated).
        """
        existing = payload.get(config.field)

        if existing is not None:
            # Parse existing to UUID - correlation IDs are always UUIDs
            correlation_id = UUID(str(existing))
        else:
            # Generate new UUID
            correlation_id = uuid4()
            payload[config.field] = str(correlation_id)

        return correlation_id
