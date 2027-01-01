# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The vector store handlers embed through the embedding effect (OMN-20295).

Loads the real contract, wires it with ``wire_from_manifest`` against a real
container prepared by ``wire_infrastructure_services``, and runs both handlers
through the registered embedding handler. Only the embedding handler's
transport and the Qdrant client are replaced.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
from uuid import UUID

import pytest

from omnibase_core.models.container.model_onex_container import ModelONEXContainer
from omnibase_infra.nodes.node_llm_embedding_effect.handlers.handler_embedding_openai_compatible import (
    HandlerEmbeddingOpenaiCompatible,
)
from omnibase_infra.nodes.node_vector_store_effect.handlers.handler_vector_search import (
    HandlerVectorSearch,
)
from omnibase_infra.nodes.node_vector_store_effect.handlers.handler_vector_upsert import (
    HandlerVectorUpsert,
)
from omnibase_infra.nodes.node_vector_store_effect.models.model_vector_document import (
    ModelVectorDocument,
)
from omnibase_infra.nodes.node_vector_store_effect.models.model_vector_store_request import (
    ModelVectorStoreRequest,
)
from omnibase_infra.protocols.protocol_text_embedder import ProtocolTextEmbedder
from omnibase_infra.runtime.auto_wiring import (
    discover_contracts_from_paths,
    wire_from_manifest,
)
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine
from omnibase_infra.runtime.util_container_wiring import wire_infrastructure_services

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

NODES = Path(__file__).resolve().parents[2] / "src/omnibase_infra/nodes"
_URL = "http://embedding.invalid:8100"


@pytest.fixture
async def container() -> ModelONEXContainer:
    wired = ModelONEXContainer()
    await wire_infrastructure_services(wired)
    return wired


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Record what the embedding handler would send, and answer it."""
    calls: list[dict[str, object]] = []

    async def _transport(
        self: HandlerEmbeddingOpenaiCompatible, **kwargs: object
    ) -> dict[str, object]:
        calls.append(kwargs)
        payload = kwargs["payload"]
        assert isinstance(payload, dict)
        return {
            "data": [
                {"index": index, "embedding": [float(index), 1.0]}
                for index, _ in enumerate(payload["input"])
            ]
        }

    monkeypatch.setattr(
        HandlerEmbeddingOpenaiCompatible, "_execute_llm_http_call", _transport
    )
    monkeypatch.setenv("LLM_EMBEDDING_URL", _URL)
    return calls


async def test_container_registers_the_embedding_handler_as_embedder(
    container: ModelONEXContainer,
) -> None:
    embedder = await container.service_registry.resolve_service(ProtocolTextEmbedder)
    assert isinstance(embedder, HandlerEmbeddingOpenaiCompatible)


@pytest.mark.parametrize(
    ("node", "handlers"),
    [("node_vector_store_effect", 2), ("node_llm_embedding_effect", 1)],
)
async def test_contract_wires_with_zero_failures(
    container: ModelONEXContainer, node: str, handlers: int
) -> None:
    manifest = discover_contracts_from_paths([NODES / node / "contract.yaml"])
    assert len(manifest.contracts[0].handler_routing.handlers) == handlers

    report = await wire_from_manifest(
        manifest=manifest,
        dispatch_engine=MessageDispatchEngine(),
        event_bus=None,
        environment="test",
        container=container,
        subscribe_immediately=False,
    )

    assert report.total_failed == 0, [(r.outcome, r.reason) for r in report.results]
    assert report.total_wired == 1, [(r.outcome, r.reason) for r in report.results]
    assert report.total_quarantined == 0


async def test_search_embeds_through_the_effect(
    container: ModelONEXContainer, sent: list[dict[str, object]]
) -> None:
    qdrant = MagicMock()
    qdrant.query_points.return_value = MagicMock(points=[])
    handler = HandlerVectorSearch(container=container, qdrant_client=qdrant)

    result = await handler.handle(
        ModelVectorStoreRequest(operation="search", query="hello")
    )

    assert result.success, result.error_message
    assert [call["payload"] for call in sent] == [
        {"model": "embedding", "input": ["hello"]}
    ]
    assert sent[0]["url"] == f"{_URL}/v1/embeddings"
    assert qdrant.query_points.call_args.kwargs["query"] == [0.0, 1.0]


async def test_upsert_embeds_through_the_effect(
    container: ModelONEXContainer, sent: list[dict[str, object]]
) -> None:
    qdrant = MagicMock()
    handler = HandlerVectorUpsert(container=container, qdrant_client=qdrant)

    result = await handler.handle(
        ModelVectorStoreRequest(
            operation="upsert",
            documents=(
                ModelVectorDocument(
                    doc_id="00000000-0000-0000-0000-000000000001", text="a"
                ),
                ModelVectorDocument(
                    doc_id="00000000-0000-0000-0000-000000000002", text="b"
                ),
            ),
        )
    )

    assert result.success, result.error_message
    assert [call["payload"] for call in sent] == [
        {"model": "embedding", "input": ["a", "b"]}
    ]
    points = qdrant.upsert.call_args.kwargs["points"]
    assert [point.vector for point in points] == [[0.0, 1.0], [1.0, 1.0]]


async def test_upsert_splits_above_the_request_limit(
    container: ModelONEXContainer, sent: list[dict[str, object]]
) -> None:
    qdrant = MagicMock()
    handler = HandlerVectorUpsert(container=container, qdrant_client=qdrant)
    documents = tuple(
        ModelVectorDocument(doc_id=str(UUID(int=index)), text="t")
        for index in range(2049)
    )

    result = await handler.handle(
        ModelVectorStoreRequest(operation="upsert", documents=documents)
    )

    assert result.success, result.error_message
    assert len(qdrant.upsert.call_args.kwargs["points"]) == 2049
    assert len(sent) == 2
