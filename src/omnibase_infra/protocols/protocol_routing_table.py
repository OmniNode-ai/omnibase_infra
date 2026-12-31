# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy lane routing table, as far as a route lookup reads it (OMN-26485)."""

from __future__ import annotations

from typing import Protocol


class ProtocolRoutingTable(Protocol):
    def route(self, runtime_lane: str, requested_by: str) -> str: ...
