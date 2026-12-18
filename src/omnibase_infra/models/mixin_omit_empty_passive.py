# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Serialization mixin that omits an empty ``passive_topics`` field (OMN-27660)."""

from __future__ import annotations

from typing import Any

from pydantic import SerializerFunctionWrapHandler, model_serializer


class MixinOmitEmptyPassive:
    """Drop ``passive_topics`` from dumps while it is empty.

    Keeps the boot attach report byte-identical for contracts that declare no
    passive topics, while a non-empty value still round trips through the
    prebuilt manifest.
    """

    passive_topics: tuple[str, ...]

    @model_serializer(mode="wrap")
    def _omit_empty_passive_topics(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if not self.passive_topics:
            data.pop("passive_topics", None)
        return data
