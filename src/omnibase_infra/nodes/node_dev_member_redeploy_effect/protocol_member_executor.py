# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy agent's executor as a member job calls it (OMN-27397)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol


class ProtocolMemberExecutor(Protocol):
    """The executor calls a member job makes."""

    def git_pull(
        self,
        git_ref: str,
        *,
        lane: object,
        on_phase_update: Callable[..., None],
    ) -> str: ...

    def _compose_build(
        self,
        scope: object,
        sha: str,
        on_phase_update: Callable[..., None],
        *,
        build_source: object,
        runtime_lane: object,
        git_ref: str,
        services: tuple[str, ...],
    ) -> object: ...


__all__ = ["ProtocolMemberExecutor"]
