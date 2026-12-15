# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class ProtocolRecordedJob(Protocol):
    """The part of a stored job the refusal read uses."""

    errors: Sequence[str]
