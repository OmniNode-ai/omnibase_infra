# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Handler for consumer health triage with graduated response.

Graduated response policy:
    1st occurrence  -> Slack WARNING notification
    2nd occurrence  -> Slack REPEATED notification
    3rd and later   -> Create Linear ticket, or Slack REPEATED with no ticket handler

The triage restarts nothing: it sends no command, because no process reads one
(OMN-28268). Incidents are tracked by fingerprint in the PostgreSQL table
consumer_health_triage.

Gated by ENABLE_CONSUMER_HEALTH_TRIAGE env var (default off).

Related Tickets:
    - OMN-5520: Create NodeConsumerHealthTriageEffect
    - OMN-5529: Runtime Health Event Pipeline (epic)
"""

from __future__ import annotations

import logging
import os
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, cast

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.health.enum_consumer_incident_state import (
    EnumConsumerIncidentState,
)
from omnibase_infra.models.health.model_consumer_health_event import (
    ModelConsumerHealthEvent,
)

if TYPE_CHECKING:
    from asyncpg import Pool

logger = logging.getLogger(__name__)

# Graduated response thresholds
_TICKET_THRESHOLD = 3  # 3rd occurrence escalates to a ticket


class ModelTriageResult(BaseModel):
    """Result of a consumer health triage operation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fingerprint: str = Field(..., description="Event fingerprint that was triaged.")
    action: str = Field(
        ...,
        description="Action taken: 'slack_warning', 'slack_repeated', 'linear_ticket', 'suppressed'.",
    )
    incident_state: str = Field(..., description="New incident state after triage.")
    occurrence_count: int = Field(
        ..., description="Total occurrences for this fingerprint."
    )


class HandlerConsumerHealthTriage:
    """Handler that applies graduated triage response to consumer health events.

    Dependencies (injected via constructor):
        - db_pool: asyncpg connection pool for PostgreSQL
        - slack_handler: Optional callable for Slack notifications
        - linear_handler: Optional callable for Linear ticket creation

    Feature Flags:
        - ENABLE_CONSUMER_HEALTH_TRIAGE: Master gate (default off)
    """

    def __init__(
        self,
        db_pool: Pool | None = None,
        *,
        slack_handler: Callable[[str], Awaitable[None]] | None = None,
        linear_handler: Callable[..., Awaitable[None]] | None = None,
    ) -> None:
        """Initialize the triage handler.

        Args:
            db_pool: asyncpg connection pool. When None (auto-wired path),
                handle() will return a suppressed result with a warning.
            slack_handler: Async callable accepting a message string.
            linear_handler: Async callable accepting title and description kwargs.
        """
        self._db_pool = db_pool
        self._slack_handler = slack_handler
        self._linear_handler = linear_handler

    @property
    def handler_type(self) -> EnumHandlerType:
        """Architectural role: infrastructure handler for health triage."""
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """Behavioral classification: side-effecting triage operation."""
        return EnumHandlerTypeCategory.EFFECT

    @staticmethod
    def is_enabled() -> bool:
        """Check if consumer health triage is enabled."""
        return os.environ.get(  # ONEX_EXCLUDE: env
            "ENABLE_CONSUMER_HEALTH_TRIAGE", ""
        ).strip().lower() in {"1", "true", "yes", "on"}

    async def handle(self, event: ModelConsumerHealthEvent) -> ModelTriageResult:
        """Apply graduated triage to a consumer health event.

        Args:
            event: The consumer health event to triage.

        Returns:
            ModelTriageResult with action taken and new state.
        """
        if self._db_pool is None:
            logger.warning(
                "HandlerConsumerHealthTriage: db_pool not configured, suppressing event"
            )
            return ModelTriageResult(
                fingerprint=event.fingerprint,
                action="suppressed",
                incident_state=EnumConsumerIncidentState.OPEN,
                occurrence_count=0,
            )

        if not self.is_enabled():
            return ModelTriageResult(
                fingerprint=event.fingerprint,
                action="suppressed",
                incident_state=EnumConsumerIncidentState.OPEN,
                occurrence_count=0,
            )

        # Upsert incident in consumer_health_triage table
        incident = await self._upsert_incident(event)
        occurrence_count = cast("int", incident["occurrence_count"])

        # Graduated response logic
        if occurrence_count >= _TICKET_THRESHOLD and self._linear_handler is not None:
            await self._create_linear_ticket(event, occurrence_count)
            await self._update_incident_state(
                event.fingerprint, EnumConsumerIncidentState.TICKETED
            )
            return ModelTriageResult(
                fingerprint=event.fingerprint,
                action="linear_ticket",
                incident_state=EnumConsumerIncidentState.TICKETED,
                occurrence_count=occurrence_count,
            )
        elif occurrence_count >= 2:
            # 2nd+ occurrence — Slack repeated notification
            await self._send_slack_notification(event, repeated=True)
            return ModelTriageResult(
                fingerprint=event.fingerprint,
                action="slack_repeated",
                incident_state=EnumConsumerIncidentState.OPEN,
                occurrence_count=occurrence_count,
            )
        else:
            # 1st occurrence — Slack warning
            await self._send_slack_notification(event, repeated=False)
            return ModelTriageResult(
                fingerprint=event.fingerprint,
                action="slack_warning",
                incident_state=EnumConsumerIncidentState.OPEN,
                occurrence_count=occurrence_count,
            )

    async def _upsert_incident(
        self, event: ModelConsumerHealthEvent
    ) -> dict[str, object]:
        """Upsert incident row in consumer_health_triage table.

        Returns dict with at least 'occurrence_count'.
        """
        assert self._db_pool is not None  # guarded by handle() None-check
        async with self._db_pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO consumer_health_triage (
                    fingerprint, consumer_id, consumer_group, topic,
                    event_type, severity, incident_state,
                    occurrence_count, first_seen_at, last_seen_at,
                    error_message, service_name, hostname, correlation_id
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, 1, NOW(), NOW(), $8, $9, $10, $11)
                ON CONFLICT (fingerprint) WHERE incident_state IN ('open', 'acknowledged')
                DO UPDATE SET
                    occurrence_count = consumer_health_triage.occurrence_count + 1,
                    last_seen_at = NOW(),
                    severity = EXCLUDED.severity,
                    error_message = EXCLUDED.error_message,
                    correlation_id = EXCLUDED.correlation_id
                RETURNING occurrence_count, incident_state
                """,
                event.fingerprint,
                event.consumer_identity,
                event.consumer_group,
                event.topic,
                event.event_type.value,
                event.severity.value,
                EnumConsumerIncidentState.OPEN.value,
                event.error_message,
                event.service_label,
                event.hostname,
                str(event.correlation_id),
            )
            if row is None:
                # Insert without ON CONFLICT (fingerprint has resolved/ticketed incident)
                row = await conn.fetchrow(
                    """
                    INSERT INTO consumer_health_triage (
                        fingerprint, consumer_id, consumer_group, topic,
                        event_type, severity, incident_state,
                        occurrence_count, first_seen_at, last_seen_at,
                        error_message, service_name, hostname, correlation_id
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, 1, NOW(), NOW(), $8, $9, $10, $11)
                    RETURNING occurrence_count, incident_state
                    """,
                    event.fingerprint,
                    event.consumer_identity,
                    event.consumer_group,
                    event.topic,
                    event.event_type.value,
                    event.severity.value,
                    EnumConsumerIncidentState.OPEN.value,
                    event.error_message,
                    event.service_label,
                    event.hostname,
                    str(event.correlation_id),
                )
            return (
                dict(row) if row else {"occurrence_count": 1, "incident_state": "open"}
            )

    async def _update_incident_state(
        self, fingerprint: str, state: EnumConsumerIncidentState
    ) -> None:
        """Update the incident state for a fingerprint."""
        assert self._db_pool is not None  # guarded by handle() None-check
        async with self._db_pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE consumer_health_triage
                SET incident_state = $1, escalated_at = CASE WHEN $1 = 'ticketed' THEN NOW() ELSE escalated_at END
                WHERE fingerprint = $2 AND incident_state NOT IN ('resolved')
                """,
                state.value,
                fingerprint,
            )

    async def _send_slack_notification(
        self, event: ModelConsumerHealthEvent, *, repeated: bool
    ) -> None:
        """Send a Slack notification for the health event."""
        if self._slack_handler is None:
            logger.debug("Slack handler not configured, skipping notification")
            return

        try:
            prefix = "REPEATED" if repeated else "WARNING"
            message = (
                f"[{prefix}] Consumer health: {event.event_type.value} "
                f"on {event.topic} ({event.consumer_identity})"
            )
            if event.error_message:
                message += f"\nError: {event.error_message}"
            await self._slack_handler(message)
        except Exception:  # noqa: BLE001 - best-effort notification
            logger.debug("Failed to send Slack notification", exc_info=True)

    async def _create_linear_ticket(
        self, event: ModelConsumerHealthEvent, occurrence_count: int
    ) -> None:
        """Create a Linear ticket for an unresolvable consumer health issue."""
        if self._linear_handler is None:
            logger.debug("Linear handler not configured, skipping ticket creation")
            return

        try:
            title = (
                f"Consumer health: {event.event_type.value} on {event.topic} "
                f"({occurrence_count} occurrences)"
            )
            description = (
                f"Consumer: {event.consumer_identity}\n"
                f"Group: {event.consumer_group}\n"
                f"Topic: {event.topic}\n"
                f"Event: {event.event_type.value}\n"
                f"Severity: {event.severity.value}\n"
                f"Occurrences: {occurrence_count}\n"
                f"Error: {event.error_message}\n"
                f"Fingerprint: {event.fingerprint}\n"
            )
            await self._linear_handler(title=title, description=description)
        except Exception:  # noqa: BLE001 - best-effort ticket creation
            logger.debug("Failed to create Linear ticket", exc_info=True)


__all__ = ["HandlerConsumerHealthTriage", "ModelTriageResult"]
