# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Handler that upserts documents with embeddings into Qdrant.

This is an EFFECT handler -- it performs Qdrant I/O and embeds through the
embedding effect (``ProtocolTextEmbedder``).

Ported from archive: ai-dev/containers/vector_store.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid as uuid_mod
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from omnibase_core.models.container.model_onex_container import (
        ModelONEXContainer,
    )

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.nodes.node_vector_store_effect.contract_descriptor import (
    contract_qdrant_url,
)
from omnibase_infra.nodes.node_vector_store_effect.models.model_vector_store_request import (
    ModelVectorStoreRequest,
)
from omnibase_infra.nodes.node_vector_store_effect.models.model_vector_store_result import (
    ModelVectorStoreResult,
)
from omnibase_infra.protocols.protocol_text_embedder import ProtocolTextEmbedder

logger = logging.getLogger(__name__)


class HandlerVectorUpsert:
    """Upserts documents into a Qdrant collection.

    Generates embeddings through the embedding effect, then stores
    vectors + payloads in Qdrant.
    """

    def __init__(
        self,
        container: ModelONEXContainer,
        qdrant_client: QdrantClient | None = None,
    ) -> None:
        self._container = container
        self._qdrant_client = qdrant_client

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def handle(self, request: ModelVectorStoreRequest) -> ModelVectorStoreResult:
        """Upsert documents into the vector store.

        Args:
            request: Vector store request with documents to upsert.

        Returns:
            ModelVectorStoreResult with upserted document IDs.
        """
        if not request.documents:
            return ModelVectorStoreResult(
                correlation_id=request.correlation_id,
                success=False,
                operation="upsert",
                error_message="No documents provided for upsert.",
            )

        logger.info(
            "Vector upsert | collection=%s docs=%d correlation_id=%s",
            request.collection_name,
            len(request.documents),
            request.correlation_id,
        )

        texts = [doc.text for doc in request.documents]

        # Generate embeddings through the embedding effect
        try:
            embeddings = await self._generate_embeddings(texts)
        except Exception as exc:
            logger.exception(
                "Embedding generation failed | correlation_id=%s",
                request.correlation_id,
            )
            return ModelVectorStoreResult(
                correlation_id=request.correlation_id,
                success=False,
                operation="upsert",
                error_message=f"Embedding generation failed: {exc}",
            )

        # Build Qdrant points
        try:
            from qdrant_client.models import PointStruct
        except ImportError:
            return ModelVectorStoreResult(
                correlation_id=request.correlation_id,
                success=False,
                operation="upsert",
                error_message="qdrant-client is required for vector store operations.",
            )

        doc_ids: list[str] = []
        points: list[PointStruct] = []
        for doc, embedding in zip(request.documents, embeddings, strict=True):
            doc_id = doc.doc_id or str(uuid_mod.uuid4())
            doc_ids.append(doc_id)
            payload = {"text": doc.text, **doc.metadata}
            points.append(PointStruct(id=doc_id, vector=embedding, payload=payload))

        try:
            client = self._get_qdrant_client()
            await asyncio.to_thread(
                client.upsert,
                collection_name=request.collection_name,
                points=points,
            )
        except Exception as exc:
            logger.exception(
                "Qdrant upsert failed | correlation_id=%s", request.correlation_id
            )
            return ModelVectorStoreResult(
                correlation_id=request.correlation_id,
                success=False,
                operation="upsert",
                error_message=f"Qdrant upsert failed: {exc}",
            )

        logger.info(
            "Vector upsert complete | collection=%s ids=%d correlation_id=%s",
            request.collection_name,
            len(doc_ids),
            request.correlation_id,
        )
        return ModelVectorStoreResult(
            correlation_id=request.correlation_id,
            success=True,
            operation="upsert",
            upserted_ids=tuple(doc_ids),
        )

    def _get_qdrant_client(self) -> QdrantClient:
        """Get or lazily create a Qdrant client."""
        if self._qdrant_client is not None:
            return self._qdrant_client

        from qdrant_client import QdrantClient

        qdrant_url = contract_qdrant_url()
        self._qdrant_client = QdrantClient(url=qdrant_url)
        return self._qdrant_client

    async def _generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings through the embedding effect."""
        embedding_url = os.environ.get(  # ONEX_EXCLUDE: archive port
            "LLM_EMBEDDING_URL", ""
        )
        if not embedding_url:
            raise RuntimeError("LLM_EMBEDDING_URL is not configured")

        # Widened to `type`: mypy refuses a protocol class as `type[T]`, and
        # calls a cast to its own `type[...]` redundant under --strict.
        embedder: ProtocolTextEmbedder = (
            await self._container.service_registry.resolve_service(
                cast("type", ProtocolTextEmbedder)
            )
        )
        return await embedder.embed_texts(
            texts, base_url=embedding_url, model="embedding"
        )
