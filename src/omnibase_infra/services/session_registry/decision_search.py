# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Semantic search over session decisions stored in Qdrant.

Provides a query interface for finding semantically similar decisions
across tasks. Used by the resume_session skill to enrich resume context
with related decisions from other tasks (Doctrine D7: enrichment only).

Part of the Multi-Session Coordination Layer (OMN-6850, Task 14).

Methods:
    search: Embed query and search Qdrant for similar decisions.
    search_related: Find decisions from other tasks similar to a given task's.
    format_results: Human-readable formatted output for context injection.
"""

from __future__ import annotations

import logging
import os

import httpx
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from omnibase_infra.services.session_registry.decision_embedder import (
    COLLECTION_NAME,
)

logger = logging.getLogger(__name__)

# Default embedding endpoint (Qwen3-Embedding-8B on M2 Ultra)
_DEFAULT_EMBEDDING_URL = "http://192.168.86.200:8100"


class ModelDecisionSearchResult(BaseModel):
    """A single search result from Qdrant decision search.

    Contains the matched decision metadata and its similarity score.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str = Field(..., description="Task that made this decision.")
    decision_text: str = Field(..., description="The decision content.")
    context: str = Field(default="", description="Decision context.")
    score: float = Field(..., description="Cosine similarity score (0-1).")
    timestamp: str = Field(default="", description="When the decision was made.")


class DecisionSearchClient:
    """Client for semantic search over session decisions in Qdrant.

    Embeds the query text using the same Qwen3-Embedding-8B endpoint
    used by DecisionEmbedder, then queries Qdrant for nearest neighbors.
    """

    def __init__(
        self,
        *,
        qdrant: QdrantClient | None = None,
        qdrant_url: str | None = None,
        embedding_url: str | None = None,
    ) -> None:
        url = qdrant_url or os.getenv("QDRANT_URL", "http://localhost:6333")
        self._qdrant = qdrant or QdrantClient(url=url)
        self._embedding_url = embedding_url or os.getenv(
            "LLM_EMBEDDING_URL", _DEFAULT_EMBEDDING_URL
        )

    async def _get_embedding(self, text: str) -> list[float]:
        """Request an embedding vector from the embedding endpoint."""
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{self._embedding_url}/v1/embeddings",
                json={"input": text, "model": "default"},
            )
            response.raise_for_status()
            data = response.json()
            embedding: list[float] = data["data"][0]["embedding"]
            return embedding

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        task_id: str | None = None,
    ) -> list[ModelDecisionSearchResult]:
        """Search for decisions semantically similar to the query.

        Args:
            query: The search query text.
            limit: Maximum number of results.
            task_id: Optional filter to scope to a specific task.

        Returns:
            A list of search results sorted by similarity score.
        """
        vector = await self._get_embedding(query)

        query_filter = None
        if task_id:
            query_filter = qdrant_models.Filter(
                must=[
                    qdrant_models.FieldCondition(
                        key="task_id",
                        match=qdrant_models.MatchValue(value=task_id),
                    ),
                ],
            )

        points = self._qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,
            query_filter=query_filter,
            limit=limit,
        ).points

        return [_scored_point_to_result(p) for p in points]

    async def search_related(
        self,
        task_id: str,
        *,
        limit: int = 5,
    ) -> list[ModelDecisionSearchResult]:
        """Find decisions from OTHER tasks similar to those in the given task.

        Retrieves decisions for ``task_id``, then searches for semantically
        similar decisions in other tasks. Useful for "what did we decide
        about similar problems in the past?"

        Args:
            task_id: The task whose decisions to use as queries.
            limit: Maximum number of results per query.

        Returns:
            Deduplicated list of related decisions from other tasks.
        """
        # First, retrieve all decisions for this task.
        task_filter = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="task_id",
                    match=qdrant_models.MatchValue(value=task_id),
                ),
            ],
        )

        task_points = self._qdrant.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=task_filter,
            limit=20,
        )[0]

        if not task_points:
            return []

        # For each task decision, search for similar decisions in other tasks.
        exclude_filter = qdrant_models.Filter(
            must_not=[
                qdrant_models.FieldCondition(
                    key="task_id",
                    match=qdrant_models.MatchValue(value=task_id),
                ),
            ],
        )

        seen_ids: set[str] = set()
        results: list[ModelDecisionSearchResult] = []

        for point in task_points:
            if not isinstance(point.vector, list):
                continue

            related = self._qdrant.query_points(
                collection_name=COLLECTION_NAME,
                query=point.vector,
                query_filter=exclude_filter,
                limit=limit,
            ).points

            for rp in related:
                point_id = str(rp.id)
                if point_id not in seen_ids:
                    seen_ids.add(point_id)
                    results.append(_scored_point_to_result(rp))

        # Sort by score descending and limit.
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:limit]

    @staticmethod
    def format_results(results: list[ModelDecisionSearchResult]) -> str:
        """Format search results into a human-readable string.

        Args:
            results: The search results to format.

        Returns:
            A multi-line markdown string.
        """
        if not results:
            return "No related decisions found."

        lines: list[str] = []
        for r in results:
            lines.append(f"- {r.task_id} ({r.score:.2f}): {r.decision_text}")
            if r.context:
                lines.append(f"  Context: {r.context}")
        return "\n".join(lines)


def _scored_point_to_result(
    point: qdrant_models.ScoredPoint,
) -> ModelDecisionSearchResult:
    """Convert a Qdrant ScoredPoint to a ModelDecisionSearchResult."""
    payload = point.payload or {}
    return ModelDecisionSearchResult(
        task_id=str(payload.get("task_id", "unknown")),
        decision_text=str(payload.get("decision_text", "")),
        context=str(payload.get("context", "")),
        score=point.score if point.score is not None else 0.0,
        timestamp=str(payload.get("timestamp", "")),
    )
