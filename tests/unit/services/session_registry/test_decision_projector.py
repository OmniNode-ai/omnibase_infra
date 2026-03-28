# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Tests for the decision projector (Kafka -> Qdrant).

Tests extract_decision() for decision.recorded events, coordination
signals (PR_MERGED, TICKET_COMPLETED), malformed events, and events
without task_id.

Part of the Multi-Session Coordination Layer (OMN-6850, Task 13).
"""

from __future__ import annotations

import pytest

from omnibase_infra.services.session_registry.decision_projector import (
    CONSUMER_GROUP,
    extract_decision,
)


@pytest.mark.unit
class TestExtractDecisionFromDecisionRecorded:
    """Tests for extracting decisions from decision.recorded events."""

    def test_extracts_decision_text(self) -> None:
        event = {
            "event_type": "decision.recorded",
            "payload": {
                "session_id": "s1",
                "task_id": "OMN-1234",
                "decision_text": "Use approach B for retry logic",
                "rationale": "Approach A requires new dependency",
                "emitted_at": "2026-03-27T14:00:00Z",
            },
        }
        record = extract_decision(event)
        assert record is not None
        assert record.decision_text == "Use approach B for retry logic"
        assert record.task_id == "OMN-1234"
        assert record.session_id == "s1"

    def test_includes_rationale_as_context(self) -> None:
        event = {
            "event_type": "decision.recorded",
            "payload": {
                "session_id": "s1",
                "task_id": "OMN-1234",
                "decision_text": "Use Postgres",
                "rationale": "Already in our stack",
                "emitted_at": "2026-03-27T14:00:00Z",
            },
        }
        record = extract_decision(event)
        assert record is not None
        assert record.context == "Already in our stack"

    def test_empty_rationale_yields_empty_context(self) -> None:
        event = {
            "event_type": "decision.recorded",
            "payload": {
                "session_id": "s1",
                "task_id": "OMN-1234",
                "decision_text": "Use Postgres",
                "emitted_at": "2026-03-27T14:00:00Z",
            },
        }
        record = extract_decision(event)
        assert record is not None
        assert record.context == ""

    def test_missing_decision_text_returns_none(self) -> None:
        event = {
            "event_type": "decision.recorded",
            "payload": {
                "session_id": "s1",
                "task_id": "OMN-1234",
                "emitted_at": "2026-03-27T14:00:00Z",
            },
        }
        assert extract_decision(event) is None


@pytest.mark.unit
class TestExtractDecisionFromCoordinationSignal:
    """Tests for extracting synthetic decisions from coordination signals."""

    def test_pr_merged_with_reason(self) -> None:
        event = {
            "event_type": "coordination.signal",
            "payload": {
                "signal_type": "PR_MERGED",
                "task_id": "OMN-1234",
                "session_id": "s1",
                "payload": {
                    "pr_number": 47,
                    "reason": "All CI checks passed, approved by reviewer",
                },
                "emitted_at": "2026-03-27T14:00:00Z",
            },
        }
        record = extract_decision(event)
        assert record is not None
        assert "PR #47" in record.decision_text
        assert "All CI checks passed" in record.decision_text
        assert record.context == "From coordination signal: PR_MERGED"

    def test_ticket_completed_with_reason(self) -> None:
        event = {
            "event_type": "coordination.signal",
            "payload": {
                "signal_type": "TICKET_COMPLETED",
                "task_id": "OMN-1234",
                "session_id": "s1",
                "payload": {
                    "reason": "All acceptance criteria met",
                },
                "emitted_at": "2026-03-27T14:00:00Z",
            },
        }
        record = extract_decision(event)
        assert record is not None
        assert "Completed OMN-1234" in record.decision_text
        assert "All acceptance criteria met" in record.decision_text

    def test_signal_without_reason_returns_none(self) -> None:
        event = {
            "event_type": "coordination.signal",
            "payload": {
                "signal_type": "PR_MERGED",
                "task_id": "OMN-1234",
                "session_id": "s1",
                "payload": {"pr_number": 47},
                "emitted_at": "2026-03-27T14:00:00Z",
            },
        }
        assert extract_decision(event) is None

    def test_unknown_signal_type_returns_none(self) -> None:
        event = {
            "event_type": "coordination.signal",
            "payload": {
                "signal_type": "REBASE_NEEDED",
                "task_id": "OMN-1234",
                "session_id": "s1",
                "payload": {"reason": "branch diverged"},
                "emitted_at": "2026-03-27T14:00:00Z",
            },
        }
        assert extract_decision(event) is None


@pytest.mark.unit
class TestExtractDecisionSkips:
    """Tests for events that should be skipped."""

    def test_skips_events_without_task_id(self) -> None:
        event = {
            "event_type": "decision.recorded",
            "payload": {
                "session_id": "s1",
                "task_id": None,
                "decision_text": "something",
            },
        }
        assert extract_decision(event) is None

    def test_skips_events_with_empty_task_id(self) -> None:
        event = {
            "event_type": "decision.recorded",
            "payload": {
                "session_id": "s1",
                "task_id": "",
                "decision_text": "something",
            },
        }
        assert extract_decision(event) is None

    def test_skips_unknown_event_type(self) -> None:
        event = {
            "event_type": "prompt.submitted",
            "payload": {
                "session_id": "s1",
                "task_id": "OMN-1234",
            },
        }
        assert extract_decision(event) is None

    def test_skips_empty_event(self) -> None:
        assert extract_decision({}) is None

    def test_skips_missing_payload(self) -> None:
        event = {"event_type": "decision.recorded"}
        assert extract_decision(event) is None

    def test_skips_non_dict_payload(self) -> None:
        event = {
            "event_type": "decision.recorded",
            "payload": "not_a_dict",
        }
        assert extract_decision(event) is None

    def test_handles_missing_session_id_gracefully(self) -> None:
        event = {
            "event_type": "decision.recorded",
            "payload": {
                "task_id": "OMN-1234",
                "decision_text": "Use Postgres",
                "emitted_at": "2026-03-27T14:00:00Z",
            },
        }
        record = extract_decision(event)
        assert record is not None
        assert record.session_id == "unknown"


@pytest.mark.unit
class TestConsumerGroup:
    """Verify consumer group constant."""

    def test_consumer_group_format(self) -> None:
        assert CONSUMER_GROUP == "omnibase_infra.session_registry.decision_project.v1"
