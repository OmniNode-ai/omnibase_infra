# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The analytics read of the live consumer groups by the C28 check (OMN-28024)."""

from __future__ import annotations

from abc import ABC, abstractmethod


class ProtocolC28LiveGroupsReader(ABC):
    """The runtime's database reader, as the C28 check reads the live groups."""

    @abstractmethod
    def live_groups(self) -> list[str]:
        """The consumer groups with a window in the last ten minutes.

        Raises:
            ConsumerFlowInputError: the database could not be read.
        """
        ...
