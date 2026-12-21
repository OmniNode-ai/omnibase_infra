# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The bus reads and the one write the C28 check makes on a lane (OMN-28024)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping


class ProtocolC28BusReader(ABC):
    """The runtime's bus, as the C28 check reads it: offsets, one message, one publish."""

    @abstractmethod
    def high_watermarks(self, topic: str) -> dict[int, int]:
        """Each partition's high watermark of ``topic``."""
        ...

    @abstractmethod
    def newest_message(self, topic: str) -> tuple[int, bytes, dict[str, str]]:
        """Offset, value and headers of the newest message of ``topic``."""
        ...

    @abstractmethod
    def publish(self, topic: str, value: bytes, headers: Mapping[str, str]) -> int:
        """Publish one message and return the offset the broker stored it at."""
        ...

    @abstractmethod
    def values_between(
        self, topic: str, lows: Mapping[int, int], highs: Mapping[int, int]
    ) -> list[bytes]:
        """Every message value from ``lows`` up to, not including, ``highs``."""
        ...
