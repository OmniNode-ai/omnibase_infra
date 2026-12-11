# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The injected settings boundary for a contract's runtime HTTP mount prefix."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class ProtocolHttpMountPrefixResolver(Protocol):
    """Resolve a prefix from the owning node's typed settings snapshot.

    The node binds the store-backed implementation in its contract. The runtime
    reads no settings file or environment value and supplies no default path.
    """

    async def resolve_path_prefix(self, contract_path: Path) -> str:
        """Read the required prefix for the contract, or raise on unavailable settings."""
        ...
