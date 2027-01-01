# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Protocol for turning texts into vectors through the embedding effect (OMN-20295)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable


@runtime_checkable
class ProtocolTextEmbedder(Protocol):
    """Port filled by the handler of ``node_llm_embedding_effect``.

    Callers outside that node depend on this protocol and send no model
    request of their own.
    """

    async def embed_texts(
        self, texts: Sequence[str], *, base_url: str, model: str
    ) -> list[list[float]]:
        """Return one vector per text, in input order."""
        ...


__all__ = ["ProtocolTextEmbedder"]
