# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Anything that can read one page of the consumer-flow exposure (OMN-28024)."""

from __future__ import annotations

from typing import Protocol

from omnibase_infra.nodes.node_board_probe_effect.models.typed_dict_consumer_flow import (
    TypedDictConsumerFlowResponse,
)


class ProtocolConsumerFlowPager(Protocol):
    """The cursor walk needs the exposure's pages and nothing else of a lane."""

    def page(self, query: dict[str, str]) -> TypedDictConsumerFlowResponse:
        """Read one page of the exposure, with ``since`` set for a later page."""
        ...
