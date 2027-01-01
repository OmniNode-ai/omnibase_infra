# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""``handle`` answers a request as ``execute`` does (OMN-20295).

The corpus also feeds the adequacy receipt of this node's handler-shape flip.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest

from omnibase_infra.nodes.node_llm_embedding_effect.handlers.handler_embedding_openai_compatible import (
    HandlerEmbeddingOpenaiCompatible,
)
from omnibase_infra.nodes.node_llm_embedding_effect.models.model_llm_embedding_request import (
    ModelLlmEmbeddingRequest,
)
from omnibase_infra.nodes.node_llm_embedding_effect.models.model_llm_embedding_response import (
    ModelLlmEmbeddingResponse,
)

pytestmark = [pytest.mark.unit]

_ID = UUID("00000000-0000-4000-8000-000000000001")
_RUN_FIELDS: dict[str, bool | set[str]] = {
    "latency_ms": True,
    "timestamp": True,
    "backend_result": {"duration_ms"},
}


def _request(**overrides: object) -> ModelLlmEmbeddingRequest:
    fields: dict[str, object] = {
        "base_url": "http://model-host.invalid:8100",
        "model": "embedding",
        "texts": ("one",),
        "max_retries": 0,
        "correlation_id": _ID,
        "execution_id": _ID,
    }
    fields.update(overrides)
    return ModelLlmEmbeddingRequest.model_validate(fields)


CORPUS: tuple[ModelLlmEmbeddingRequest, ...] = (
    _request(),
    _request(texts=("one", "two"), dimensions=2),
    _request(provider_label="local", metadata=(("k", "v"),)),
)


async def answer(
    handler: HandlerEmbeddingOpenaiCompatible,
    method: str,
    request: ModelLlmEmbeddingRequest,
) -> ModelLlmEmbeddingResponse:
    """Run one entrypoint with the HTTP call replaced."""
    body = {
        "data": [
            {"index": index, "embedding": [0.1, 0.2]}
            for index in range(len(request.texts))
        ],
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
        "model": request.model,
    }
    with patch.object(
        handler, "_execute_llm_http_call", new=AsyncMock(return_value=body)
    ):
        result: ModelLlmEmbeddingResponse = await getattr(handler, method)(request)
    return result


@pytest.mark.parametrize("request_model", CORPUS, ids=["single", "two", "labelled"])
async def test_handle_answers_as_execute_does(
    request_model: ModelLlmEmbeddingRequest,
) -> None:
    assert hasattr(HandlerEmbeddingOpenaiCompatible, "handle")
    handler = HandlerEmbeddingOpenaiCompatible()

    handled = await answer(handler, "handle", request_model)
    executed = await answer(handler, "execute", request_model)

    assert handled.model_dump(exclude=_RUN_FIELDS) == executed.model_dump(
        exclude=_RUN_FIELDS
    )
