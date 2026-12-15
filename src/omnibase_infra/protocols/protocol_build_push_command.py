# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The slice of a deploy command the lab build-step push reads (OMN-27641)."""

from __future__ import annotations

from typing import Protocol


class ProtocolBuildPushCommand(Protocol):
    """The slice of a deploy command the build-step push reads."""

    pinned_images: object
    correlation_id: object
