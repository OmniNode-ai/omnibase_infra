# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""DLQ / dispatch-drop failure classification (OMN-14492).

Before this enum, both a genuinely-unregistered dispatcher and a payload that
failed its type-scoped ``event_model.model_validate`` (OMN-12416) surfaced as
the identical "No dispatcher found" WARNING and ``NO_DISPATCHER`` dispatch
status, with no ``ValidationError`` detail anywhere in the DLQ envelope. An
operator could not tell "fix the publisher" from "fix the wiring" without a
multi-hour log dig (see OMN-14484, six root-cause theories for one malformed
harness payload).

This enum is intentionally infra-local and orthogonal to the canonical
``omnibase_core.enums.enum_dispatch_status.EnumDispatchStatus`` — it is NOT a
replacement for ``EnumDispatchStatus`` and does not require a core change.
Both ``PUBLISHER_MALFORMED`` and ``NO_DISPATCHER`` still resolve to
``EnumDispatchStatus.NO_DISPATCHER`` for existing status-based branching; this
enum answers the follow-up question "why", carried in
``ModelDispatchResult.error_details['failure_class']`` and threaded through
into the DLQ envelope's structured fields.
"""

from __future__ import annotations

from enum import Enum


class EnumDlqFailureClass(str, Enum):
    """Why a message was dropped/DLQ'd at the dispatch boundary.

    Values:
        PUBLISHER_MALFORMED: A dispatcher IS registered for the event_type,
            but the payload failed ``event_model.model_validate`` for every
            type-scoped candidate (OMN-12416 payload_type matcher rejected
            it). Fix = the PRODUCER/publisher. The real pydantic
            ``ValidationError`` detail is carried alongside this value.
        NO_DISPATCHER: No dispatcher is registered for the message type at
            all — no route matched by topic/category/message_type. Fix = the
            CONSUMER wiring/deploy.
        VALID_UNROUTED: The consumer exists in code but is not loaded on this
            lane/container (registered-but-unroutable, OMN-14488 territory).
            Fix = deploy/lane wiring, or nothing. The dispatch engine cannot
            mechanically distinguish this from ``NO_DISPATCHER`` on its own
            (it only knows what is registered in this process) — operators
            apply this label from deploy/registry context.
        CONSUMER_ERROR: A dispatcher WAS selected and invoked but raised
            during handling (distinct from routing failure).
        PROJECTION_WEDGE_EXHAUSTED: A projection refused the same record the
            same way past its declared withhold bound, so the record was
            quarantined to release the partition (OMN-17379).
        DISPATCH_DEADLINE_EXCEEDED: A subscriber's handler did not return
            within the consumer's per-dispatch deadline, so the record was
            quarantined and the consume loop moved on (OMN-19355).
        IN_FLIGHT_DELIVERY_EXHAUSTED: The consumer process ended while the
            record was being dispatched, as many times as the declared limit
            (OMN-19260).
        FAILED_DELIVERY_EXHAUSTED: The handler raised, or was cancelled by a
            clean stop, on every delivery up to the declared limit (OMN-19260).
            Never replayed: a replay would start the count again.
        REDELIVERY_DECLINED: The handler raised or was cancelled once, and the
            node's contract says a second run would repeat an outside write
            (OMN-19260). Check outside before replaying it.
    """

    PUBLISHER_MALFORMED = "publisher_malformed"
    """Payload failed event_model validation for every type-scoped candidate."""

    NO_DISPATCHER = "no_dispatcher"
    """No route/dispatcher registered for this topic+category+message_type."""

    VALID_UNROUTED = "valid_unrouted"
    """Consumer exists but isn't loaded on this lane/container."""

    CONSUMER_ERROR = "consumer_error"
    """A selected dispatcher raised during handling."""

    PROJECTION_WEDGE_EXHAUSTED = "projection_wedge_exhausted"
    """A projection refused the SAME record the same way past its withhold bound.

    OMN-17379's offset withhold has no ceiling of its own: a record that wrote
    no row for a non-content reason is rewound and redelivered until the write
    path is repaired. That is right for a transient failure and wrong for a
    record whose refusal never changes -- the record blocks every later record
    on its partition, including ones that would project fine. This class marks
    the dead-letter that ENDS such a stall, and it is deliberately distinct
    from ``CONSUMER_ERROR``: a census that cannot separate "one handler raised"
    from "a partition was wedged and then released" cannot see the outage.
    """

    DISPATCH_DEADLINE_EXCEEDED = "dispatch_deadline_exceeded"
    """A handler did not return within the per-dispatch deadline (OMN-19355).

    The serial consume loop awaits each handler before it polls again, so a
    handler that never returns stops the whole group: aiokafka evicts the
    member at ``max_poll_interval_ms`` and it never rejoins, because the rejoin
    happens inside the next poll. This class marks the quarantine that ends
    such a dispatch. It is distinct from ``CONSUMER_ERROR`` because nothing
    raised: the handler is still running, abandoned, somewhere in the process.
    """

    IN_FLIGHT_DELIVERY_EXHAUSTED = "in_flight_delivery_exhausted"
    """The reader's process ended under this record up to the declared limit."""

    FAILED_DELIVERY_EXHAUSTED = "failed_delivery_exhausted"
    """Every delivery up to the declared limit raised or was cancelled."""

    REDELIVERY_DECLINED = "redelivery_declined"
    """One delivery failed and the contract declines a second (OMN-19260)."""

    def __str__(self) -> str:
        """Return the string value for serialization."""
        return self.value


__all__: list[str] = ["EnumDlqFailureClass"]
