# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the lab shadow roll reads of the Docker roll's capture (OMN-27565)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ProtocolLabShadowRollCapture(Protocol):
    """The images the dev lane tagged and built under its lock, and why they may be empty."""

    @property
    def sha(self) -> str:
        """The sha the capture belongs to."""
        ...

    @property
    def runtime_image(self) -> str:
        """The runtime image tagged for this job."""
        ...

    @property
    def infra_migrate_image(self) -> str:
        """The infra migrate image built for this job."""
        ...

    @property
    def pin_error(self) -> str | None:
        """Why the capture failed, when it did."""
        ...


__all__ = ["ProtocolLabShadowRollCapture"]
