# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One declared deploy agent instance, as far as its name is read (OMN-26485)."""

from __future__ import annotations

from typing import Protocol


class ProtocolAgentInstance(Protocol):
    name: str
