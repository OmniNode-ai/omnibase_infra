# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Runs one argv and waits for a container to be healthy (OMN-19998)."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from typing import Protocol

from omnibase_infra.handlers.store_dev_lane_install import DevLaneBranchInstallBlobs


class ProtocolComposeCommands(Protocol):
    """Runs one argv and waits for a container to be healthy."""

    blobs: DevLaneBranchInstallBlobs
    last_error: str

    def cmd_ok(
        self, argv: Sequence[str], timeout: float = ...
    ) -> subprocess.CompletedProcess[str] | None: ...

    def await_running(self, container: str) -> bool: ...


__all__ = ["ProtocolComposeCommands"]
