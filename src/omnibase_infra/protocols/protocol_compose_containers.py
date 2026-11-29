# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Reads the running containers of one compose service (OMN-19998)."""

from __future__ import annotations

from typing import Protocol


class ProtocolComposeContainers(Protocol):
    """Reads the running containers of one compose service."""

    def containers(self, service: str) -> tuple[list[str], str]: ...


__all__ = ["ProtocolComposeContainers"]
