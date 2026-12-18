# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The boot facts ``/ready`` reports beside its probes (OMN-21592).

``parse_counts`` is the number of times each contract's YAML was parsed in this
process and the total; ``time_to_ready_seconds`` is the time from boot start to the
first ready answer, ``None`` until there has been one. Neither changes readiness.
"""

from __future__ import annotations

import time

from omnibase_infra.contracts.contract_read_cache import ContractReadCache

__all__ = ["BootReadyFields"]


class BootReadyFields:
    """Boot start clock and the first-ready reading of one runtime."""

    def __init__(self) -> None:
        self._started: float = time.monotonic()
        self._time_to_ready: float | None = None

    def note(self, ready: bool) -> None:
        """Record the first ready answer; later answers leave the reading alone."""
        if ready and self._time_to_ready is None:
            self._time_to_ready = time.monotonic() - self._started

    def add_to(self, supplemental_readiness: dict[str, object]) -> None:
        """Add both fields to the ``supplemental_readiness`` body."""
        counts = ContractReadCache.parse_counts()
        supplemental_readiness["parse_counts"] = {
            "contracts": counts,
            "total": sum(counts.values()),
        }
        supplemental_readiness["time_to_ready_seconds"] = self._time_to_ready
