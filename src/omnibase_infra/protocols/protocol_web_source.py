# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
from __future__ import annotations

from typing import Protocol


class ProtocolWebSource(Protocol):
    """The declared web source a followed repository may name (OMN-22808)."""

    repository: str

    def head_ref(self) -> str | None: ...
