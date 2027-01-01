# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Semantic search over session decisions stored in Qdrant.

Methods:
  - search(query, limit, task_id) -> list[ModelDecisionSearchResult]
    Embeds the query, searches Qdrant "session_decisions" collection.
    Optional task_id filter to scope search to a specific task.

  - search_related(task_id, limit) -> list[ModelDecisionSearchResult]
    Finds decisions from OTHER tasks that are semantically similar to
    decisions made in the given task.

  - format_results(results) -> str
    Human-readable formatted output for context injection.

Collection: "session_decisions"
Embedding: through an injected embedder; this module sends no model request.

Doctrine D7: Qdrant-based decision recall is enrichment only. It should
not bloat default resume context unless it demonstrably improves real
resume quality in measured use.

Part of the Multi-Session Coordination Layer (OMN-6850, Task 14).
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from omnibase_infra.protocols.protocol_text_embedder import ProtocolTextEmbedder

logger = logging.getLogger(__name__)

_COLLECTION_NAME = "session_decisions"


class ModelDecisionSearchResult(BaseModel):
    """A single decision search result from Qdrant.

    Attributes:
        task_id: The task that made this decision.
        decision_text: The decision content.
        context: Context in which the decision was made.
        score: Similarity score (0.0 to 1.0).
        timestamp: When the decision was recorded.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str = Field(  # onex:str-not-uuid — Linear ticket ID, not a UUID
        ..., description="Task that made this decision"
    )
    decision_text: str = Field(..., description="Decision content")
    context: str = Field(default="", description="Context of the decision")
    score: float = Field(..., ge=0.0, le=1.0, description="Similarity score")
    timestamp: str = Field(default="", description="When the decision was recorded")


def _to_results(
    points: Sequence[qdrant_models.ScoredPoint],
) -> list[ModelDecisionSearchResult]:
    """Map Qdrant points to decision search results."""
    return [
        ModelDecisionSearchResult(
            task_id=str(pt.payload.get("task_id", "")) if pt.payload else "",
            decision_text=str(pt.payload.get("decision_text", ""))
            if pt.payload
            else "",
            context=str(pt.payload.get("context", "")) if pt.payload else "",
            score=round(pt.score, 4),
            timestamp=str(pt.payload.get("timestamp", "")) if pt.payload else "",
        )
        for pt in points
    ]


class DecisionSearchClient:
    """Client for semantic search over session decisions in Qdrant.

    Args:
        qdrant: QdrantClient instance (None for format-only usage).
        embedder: The embedding effect's handler (any
            ``ProtocolTextEmbedder``), or a callable that takes text and returns
            a vector (sync or async). ``search`` requires one.
        embedding_base_url: Base URL of the embedding service, passed to a
            ``ProtocolTextEmbedder``. Injected from the node contract or routing
            authority; there is no env-var fallback.
        embedding_model: Model name passed to a ``ProtocolTextEmbedder``; the
            caller supplies it from the model-routing policy.
    """

    def __init__(
        self,
        qdrant: QdrantClient | None = None,
        embedder: object | None = None,
        embedding_base_url: str = "",
        *,
        embedding_model: str,
    ) -> None:
        self._qdrant = qdrant
        self._embedder = embedder
        self._embedding_base_url = embedding_base_url
        self._embedding_model = embedding_model

    async def _embed(self, text: str) -> list[float]:
        """Embed text through the injected embedder."""
        embedder = self._embedder
        if isinstance(embedder, ProtocolTextEmbedder):
            if not self._embedding_base_url:
                raise ValueError(
                    "DecisionSearchClient.embedding_base_url is empty; "
                    "inject the URL from the node contract or routing authority "
                    "rather than relying on an env-var fallback."
                )
            vectors = await embedder.embed_texts(
                [text],
                base_url=self._embedding_base_url,
                model=self._embedding_model,
            )
            return vectors[0]
        if callable(embedder):
            result = embedder(text)
            if inspect.isawaitable(result):
                result = await result
            # Why: the constructor contract says the callable returns a vector.
            return result  # type: ignore[no-any-return]
        raise ValueError(
            "DecisionSearchClient has no embedder; inject the embedding effect's "
            "handler (ProtocolTextEmbedder)."
        )

    async def search(
        self,
        query: str,
        limit: int = 5,
        task_id: str | None = None,
    ) -> list[ModelDecisionSearchResult]:
        """Search for decisions semantically similar to the query.

        Args:
            query: Natural language search query.
            limit: Maximum number of results to return.
            task_id: Optional filter to scope results to a specific task.

        Returns:
            List of decision search results ordered by similarity.
        """
        if self._qdrant is None:
            logger.warning("Qdrant client not configured; returning empty results")
            return []

        vector = await self._embed(query)

        query_filter = None
        if task_id is not None:
            query_filter = qdrant_models.Filter(
                must=[
                    qdrant_models.FieldCondition(
                        key="task_id",
                        match=qdrant_models.MatchValue(value=task_id),
                    ),
                ],
            )

        query_result = self._qdrant.query_points(
            collection_name=_COLLECTION_NAME,
            query=vector,
            query_filter=query_filter,
            limit=limit,
        )

        return _to_results(query_result.points)

    async def search_related(
        self,
        task_id: str,
        limit: int = 5,
    ) -> list[ModelDecisionSearchResult]:
        """Find decisions from OTHER tasks similar to a given task's decisions.

        Retrieves decisions for the given task_id, then searches for
        semantically similar decisions from other tasks.

        Args:
            task_id: The task whose decisions to find related matches for.
            limit: Maximum number of results to return.

        Returns:
            List of related decisions from other tasks.
        """
        if self._qdrant is None:
            logger.warning("Qdrant client not configured; returning empty results")
            return []

        # First, get decisions for the given task
        task_filter = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="task_id",
                    match=qdrant_models.MatchValue(value=task_id),
                ),
            ],
        )

        task_decisions = self._qdrant.scroll(
            collection_name=_COLLECTION_NAME,
            scroll_filter=task_filter,
            limit=10,
            with_vectors=True,
        )

        points, _ = task_decisions
        if not points:
            logger.info("No decisions found for task %s", task_id)
            return []

        # Use the first decision's vector as the search query
        # and exclude the source task from results
        search_vector = points[0].vector
        if not isinstance(search_vector, list):
            logger.warning("Unexpected vector type for task %s", task_id)
            return []

        exclude_filter = qdrant_models.Filter(
            must_not=[
                qdrant_models.FieldCondition(
                    key="task_id",
                    match=qdrant_models.MatchValue(value=task_id),
                ),
            ],
        )

        query_result = self._qdrant.query_points(
            collection_name=_COLLECTION_NAME,
            query=search_vector,
            query_filter=exclude_filter,
            limit=limit,
        )

        return _to_results(query_result.points)

    def format_results(self, results: list[ModelDecisionSearchResult]) -> str:
        """Format search results as human-readable text for context injection.

        Args:
            results: List of decision search results to format.

        Returns:
            Formatted string suitable for injecting into agent context.
        """
        if not results:
            return "No related decisions found."

        lines: list[str] = ["--- RELATED DECISIONS ---"]
        for r in results:
            lines.append(f"[{r.task_id}] (score: {r.score}) {r.decision_text}")
            if r.context:
                lines.append(f"  Context: {r.context}")
            if r.timestamp:
                lines.append(f"  Timestamp: {r.timestamp}")
            lines.append("")
        lines.append("---")
        return "\n".join(lines)


__all__ = ["DecisionSearchClient", "ModelDecisionSearchResult"]
