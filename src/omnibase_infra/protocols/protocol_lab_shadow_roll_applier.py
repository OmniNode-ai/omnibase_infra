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
    """The operations of the agent's applier the roll and the merge-build push use."""

    repo_dir: Path

    def _run(
        self, argv: Sequence[str], *, check: bool = ..., **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        """Run one host command through the applier's runner."""
        ...

    def archive_overlay(self, destination: Path) -> str:
        """Archive the overlay source into ``destination``; the commit archived."""
        ...

    def build_and_import(
        self,
        *,
        tree: Path,
        dockerfile: str,
        context: str,
        target: str,
        timeout: int,
    ) -> None:
        """Build one image from ``tree`` onto the host daemon; raise when it fails."""
        ...

    def _write_at(self, path: Path, **kwargs: object) -> Path:
        """Write one lab lane record at ``path``."""
        ...


__all__ = ["ProtocolLabShadowRollApplier"]
