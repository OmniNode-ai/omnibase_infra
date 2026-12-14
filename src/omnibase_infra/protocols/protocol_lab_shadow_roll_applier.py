# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the lab shadow roll needs from the deploy agent's overlay applier (OMN-27565)."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class ProtocolLabShadowRollApplier(Protocol):
    """The three operations of the agent's applier the roll uses."""

    def _run(
        self, argv: Sequence[str], *, check: bool = ..., **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        """Run one host command through the applier's runner."""
        ...

    def archive_overlay(self, destination: Path) -> str:
        """Archive the overlay source into ``destination``; the commit archived."""
        ...

    def _write_at(self, path: Path, **kwargs: object) -> Path:
        """Write one lab lane record at ``path``."""
        ...


__all__ = ["ProtocolLabShadowRollApplier"]
