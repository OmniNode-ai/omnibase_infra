# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to send one C16 probe submission (OMN-18925)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelC16SubmitRequest:
    """Where to submit, what to submit, and the HTTP call that sends it.

    ``refusal_pause_seconds`` is the pause before a submit the gateway could not
    authenticate is sent once more; None never sends it again.
    """

    url: str
    body: Mapping[str, object]
    http: Callable[..., tuple[int | None, object, str | None]]
    api_key: str = field(repr=False)
    timeout: float
    refusal_pause_seconds: float | None = None
