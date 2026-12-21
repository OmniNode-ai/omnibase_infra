# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The HTTP read of a lane's consumer-flow exposure by the C28 check (OMN-28024)."""

from __future__ import annotations

from abc import ABC, abstractmethod


class ProtocolC28ExposureReader(ABC):
    """The runtime's HTTP client, as the C28 check reads the exposure."""

    @abstractmethod
    def get_json(self, url: str, timeout_seconds: float) -> object:
        """GET ``url`` and return its decoded JSON body.

        Raises:
            ConsumerFlowInputError: the request failed or the body is not JSON.
        """
        ...
