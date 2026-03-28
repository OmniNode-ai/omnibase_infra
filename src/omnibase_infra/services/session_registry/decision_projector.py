# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Decision projector -- Kafka consumer that projects decision events into Qdrant.

Subscribes to ``onex.evt.omniclaude.decision-recorded.v1`` and extracts
decision records for embedding and upsert into Qdrant. Also indexes
decisions from coordination signals (PR_MERGED, TICKET_COMPLETED).

Part of the Multi-Session Coordination Layer (OMN-6850, Task 13).

Architecture:
    Kafka (onex.evt.omniclaude.decision-recorded.v1,
           onex.evt.omniclaude.session-coordination-signal.v1)
           |
           v
    DecisionProjector.extract_decision()
           |
           v
    DecisionEmbedder.embed_and_upsert()
           |
           v
    Qdrant ("session_decisions" collection)

Design decisions:
    - Pure function extraction: ``extract_decision()`` extracts a
      ``ModelDecisionRecord`` from a raw event dict for unit testing
      without Kafka or Qdrant dependencies.
    - Events without ``task_id`` are silently skipped.
    - Coordination signals with rationale or summary are converted to
      synthetic decision records for semantic recall.
    - Consumer group: ``omnibase_infra.session_registry.decision_project.v1``
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from omnibase_infra.services.session_registry.decision_embedder import (
    ModelDecisionRecord,
)

logger = logging.getLogger(__name__)

# Consumer group for the decision projector.
CONSUMER_GROUP = "omnibase_infra.session_registry.decision_project.v1"

# Coordination signal types that produce synthetic decisions.
_SIGNAL_DECISION_TEMPLATES: dict[str, str] = {
    "PR_MERGED": "Decided to merge PR #{pr_number}: {reason}",
    "TICKET_COMPLETED": "Completed {task_id}: {reason}",
}


def extract_decision(
    event: dict[str, object],
) -> ModelDecisionRecord | None:
    """Extract a decision record from a raw Kafka event.

    Handles two event types:
        1. ``decision.recorded`` -- direct decision events with decision_text.
        2. ``coordination.signal`` -- PR_MERGED/TICKET_COMPLETED with rationale
           are converted to synthetic decision records.

    Returns None if the event has no task_id, is malformed, or does not
    contain decision-relevant content. Never raises -- all errors are
    logged and swallowed to preserve projector liveness.

    Args:
        event: Raw deserialized Kafka event dict.

    Returns:
        A ModelDecisionRecord ready for embedding, or None if skipped.
    """
    try:
        event_type = event.get("event_type")
        if not isinstance(event_type, str):
            return None

        payload = event.get("payload")
        if not isinstance(payload, dict):
            return None

        task_id = payload.get("task_id")
        if not task_id or not isinstance(task_id, str):
            return None

        session_id = payload.get("session_id")
        if not isinstance(session_id, str):
            session_id = "unknown"

        emitted_at = payload.get("emitted_at")
        timestamp = _parse_timestamp(emitted_at)

        if event_type == "decision.recorded":
            return _extract_from_decision_event(payload, task_id, session_id, timestamp)

        if event_type == "coordination.signal":
            return _extract_from_coordination_signal(
                payload, task_id, session_id, timestamp
            )

        return None

    except (KeyError, TypeError, ValueError, AttributeError):
        logger.warning(
            "decision_projector_extract_failed",
            exc_info=True,
            extra={"event_type": event.get("event_type", "unknown")},
        )
        return None


def _extract_from_decision_event(
    payload: dict[str, object],
    task_id: str,
    session_id: str,
    timestamp: datetime,
) -> ModelDecisionRecord | None:
    """Extract a decision record from a decision.recorded event."""
    decision_text = payload.get("decision_text")
    if not decision_text or not isinstance(decision_text, str):
        return None

    rationale = payload.get("rationale")
    context = str(rationale) if rationale else ""

    return ModelDecisionRecord(
        task_id=task_id,
        session_id=session_id,
        decision_text=decision_text,
        context=context,
        timestamp=timestamp,
    )


def _extract_from_coordination_signal(
    payload: dict[str, object],
    task_id: str,
    session_id: str,
    timestamp: datetime,
) -> ModelDecisionRecord | None:
    """Extract a synthetic decision from a coordination signal."""
    signal_type = payload.get("signal_type")
    if not isinstance(signal_type, str):
        return None

    template = _SIGNAL_DECISION_TEMPLATES.get(signal_type)
    if not template:
        return None

    # Extract signal-specific payload for template formatting.
    signal_payload = payload.get("payload", {})
    if not isinstance(signal_payload, dict):
        signal_payload = {}

    reason = signal_payload.get("reason", payload.get("reason", ""))
    if not isinstance(reason, str):
        reason = str(reason) if reason else ""

    pr_number = signal_payload.get("pr_number", "")

    # Only create synthetic decision if there's substantive content.
    if not reason:
        return None

    decision_text = template.format(
        task_id=task_id,
        pr_number=pr_number,
        reason=reason,
    )

    return ModelDecisionRecord(
        task_id=task_id,
        session_id=session_id,
        decision_text=decision_text,
        context=f"From coordination signal: {signal_type}",
        timestamp=timestamp,
    )


def _parse_timestamp(value: object) -> datetime:
    """Parse a timestamp from an event payload.

    Args:
        value: The raw timestamp value (ISO string or None).

    Returns:
        A timezone-aware datetime.
    """
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=UTC)
            return parsed
        except ValueError:
            pass
    return datetime.now(tz=UTC)
