# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Tests for the semantic decision search client.

Tests ModelDecisionSearchResult creation, DecisionSearchClient.search()
and search_related() with mocked Qdrant, and format_results() output.

Part of the Multi-Session Coordination Layer (OMN-6850, Task 14).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from omnibase_infra.services.session_registry.decision_search import (
    DecisionSearchClient,
    ModelDecisionSearchResult,
    _scored_point_to_result,
)


@pytest.mark.unit
class TestModelDecisionSearchResult:
    """Tests for ModelDecisionSearchResult validation."""

    def test_valid_creation(self) -> None:
        result = ModelDecisionSearchResult(
            task_id="OMN-1234",
            decision_text="Use Postgres for session state",
            context="Multi-session coordination",
            score=0.92,
            timestamp="2026-03-27T14:00:00Z",
        )
        assert result.score == 0.92
        assert result.task_id == "OMN-1234"

    def test_frozen_immutability(self) -> None:
        result = ModelDecisionSearchResult(
            task_id="OMN-1234",
            decision_text="test",
            score=0.5,
        )
        with pytest.raises(Exception):
            result.score = 0.9  # type: ignore[misc]

    def test_forbids_extra_fields(self) -> None:
        with pytest.raises(Exception):
            ModelDecisionSearchResult(
                task_id="OMN-1234",
                decision_text="test",
                score=0.5,
                unknown="bad",  # type: ignore[call-arg]
            )

    def test_defaults(self) -> None:
        result = ModelDecisionSearchResult(
            task_id="OMN-1234",
            decision_text="test",
            score=0.5,
        )
        assert result.context == ""
        assert result.timestamp == ""


@pytest.mark.unit
class TestFormatResults:
    """Tests for DecisionSearchClient.format_results()."""

    def test_format_single_result(self) -> None:
        results = [
            ModelDecisionSearchResult(
                task_id="OMN-1234",
                decision_text="Use Postgres for session state",
                context="coordination design",
                score=0.92,
                timestamp="2026-03-27T14:00:00Z",
            ),
        ]
        client = DecisionSearchClient(qdrant=MagicMock())
        formatted = client.format_results(results)
        assert "OMN-1234" in formatted
        assert "0.92" in formatted
        assert "Postgres" in formatted

    def test_format_multiple_results(self) -> None:
        results = [
            ModelDecisionSearchResult(
                task_id="OMN-1234",
                decision_text="Use Postgres",
                score=0.92,
            ),
            ModelDecisionSearchResult(
                task_id="OMN-1230",
                decision_text="Use Redis for caching",
                context="performance optimization",
                score=0.71,
            ),
        ]
        client = DecisionSearchClient(qdrant=MagicMock())
        formatted = client.format_results(results)
        assert "OMN-1234" in formatted
        assert "OMN-1230" in formatted
        assert "0.92" in formatted
        assert "0.71" in formatted
        assert "performance optimization" in formatted

    def test_format_empty_results(self) -> None:
        client = DecisionSearchClient(qdrant=MagicMock())
        formatted = client.format_results([])
        assert formatted == "No related decisions found."

    def test_format_result_without_context(self) -> None:
        results = [
            ModelDecisionSearchResult(
                task_id="OMN-1234",
                decision_text="Use Postgres",
                score=0.85,
            ),
        ]
        client = DecisionSearchClient(qdrant=MagicMock())
        formatted = client.format_results(results)
        assert "Context:" not in formatted


@pytest.mark.unit
class TestScoredPointToResult:
    """Tests for _scored_point_to_result conversion."""

    def test_converts_scored_point(self) -> None:
        point = MagicMock()
        point.id = "test-uuid"
        point.score = 0.88
        point.payload = {
            "task_id": "OMN-1234",
            "decision_text": "Use Postgres",
            "context": "coordination",
            "timestamp": "2026-03-27T14:00:00Z",
        }
        result = _scored_point_to_result(point)
        assert result.task_id == "OMN-1234"
        assert result.decision_text == "Use Postgres"
        assert result.score == 0.88

    def test_handles_missing_payload(self) -> None:
        point = MagicMock()
        point.id = "test-uuid"
        point.score = 0.5
        point.payload = None
        result = _scored_point_to_result(point)
        assert result.task_id == "unknown"
        assert result.score == 0.5

    def test_handles_none_score(self) -> None:
        point = MagicMock()
        point.id = "test-uuid"
        point.score = None
        point.payload = {"task_id": "OMN-1234", "decision_text": "test"}
        result = _scored_point_to_result(point)
        assert result.score == 0.0


@pytest.mark.unit
class TestDecisionSearchClientSearch:
    """Tests for DecisionSearchClient.search() with mocked Qdrant."""

    @pytest.mark.asyncio
    async def test_search_returns_results(self) -> None:
        mock_qdrant = MagicMock()
        mock_point = MagicMock()
        mock_point.id = "uuid-1"
        mock_point.score = 0.9
        mock_point.payload = {
            "task_id": "OMN-1234",
            "decision_text": "Use Kafka",
            "context": "",
            "timestamp": "2026-03-27T14:00:00Z",
        }
        mock_qdrant.query_points.return_value = MagicMock(points=[mock_point])

        fake_vector = [0.1] * 1024

        with patch.object(
            DecisionSearchClient,
            "_get_embedding",
            new_callable=AsyncMock,
            return_value=fake_vector,
        ):
            client = DecisionSearchClient(qdrant=mock_qdrant)
            results = await client.search("Kafka usage")

        assert len(results) == 1
        assert results[0].task_id == "OMN-1234"
        assert results[0].score == 0.9

    @pytest.mark.asyncio
    async def test_search_with_task_filter(self) -> None:
        mock_qdrant = MagicMock()
        mock_qdrant.query_points.return_value = MagicMock(points=[])
        fake_vector = [0.1] * 1024

        with patch.object(
            DecisionSearchClient,
            "_get_embedding",
            new_callable=AsyncMock,
            return_value=fake_vector,
        ):
            client = DecisionSearchClient(qdrant=mock_qdrant)
            await client.search("Kafka", task_id="OMN-1234")

        call_kwargs = mock_qdrant.query_points.call_args
        assert call_kwargs.kwargs["query_filter"] is not None

    @pytest.mark.asyncio
    async def test_search_without_filter(self) -> None:
        mock_qdrant = MagicMock()
        mock_qdrant.query_points.return_value = MagicMock(points=[])
        fake_vector = [0.1] * 1024

        with patch.object(
            DecisionSearchClient,
            "_get_embedding",
            new_callable=AsyncMock,
            return_value=fake_vector,
        ):
            client = DecisionSearchClient(qdrant=mock_qdrant)
            await client.search("Kafka")

        call_kwargs = mock_qdrant.query_points.call_args
        assert call_kwargs.kwargs["query_filter"] is None


@pytest.mark.unit
class TestDecisionSearchClientSearchRelated:
    """Tests for DecisionSearchClient.search_related()."""

    @pytest.mark.asyncio
    async def test_search_related_empty_task(self) -> None:
        mock_qdrant = MagicMock()
        mock_qdrant.scroll.return_value = ([], None)

        client = DecisionSearchClient(qdrant=mock_qdrant)
        results = await client.search_related("OMN-1234")

        assert results == []

    @pytest.mark.asyncio
    async def test_search_related_deduplicates(self) -> None:
        mock_qdrant = MagicMock()

        # Task has one decision point with a vector.
        task_point = MagicMock()
        task_point.vector = [0.1] * 1024
        mock_qdrant.scroll.return_value = ([task_point], None)

        # Related search returns two points.
        related_1 = MagicMock()
        related_1.id = "uuid-r1"
        related_1.score = 0.85
        related_1.payload = {
            "task_id": "OMN-5678",
            "decision_text": "Use Redis",
            "context": "",
            "timestamp": "",
        }
        related_2 = MagicMock()
        related_2.id = "uuid-r1"  # Same ID = duplicate
        related_2.score = 0.85
        related_2.payload = {
            "task_id": "OMN-5678",
            "decision_text": "Use Redis",
            "context": "",
            "timestamp": "",
        }
        mock_qdrant.query_points.return_value = MagicMock(points=[related_1, related_2])

        client = DecisionSearchClient(qdrant=mock_qdrant)
        results = await client.search_related("OMN-1234")

        # Deduplication should keep only one.
        assert len(results) == 1
        assert results[0].task_id == "OMN-5678"

    @pytest.mark.asyncio
    async def test_search_related_skips_non_vector_points(self) -> None:
        mock_qdrant = MagicMock()

        # Task point without a vector list.
        task_point = MagicMock()
        task_point.vector = None  # No vector
        mock_qdrant.scroll.return_value = ([task_point], None)

        client = DecisionSearchClient(qdrant=mock_qdrant)
        results = await client.search_related("OMN-1234")

        assert results == []
        mock_qdrant.query_points.assert_not_called()
