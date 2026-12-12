# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy agent's job store as a member job calls it (OMN-27397)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol
from uuid import UUID


class ProtocolMemberJobStore(Protocol):
    """The job store calls a member job makes."""

    def update_phase(self, cid: UUID, phase: object, status: object) -> None: ...

    def record_git_sha(self, cid: UUID, sha: str) -> None: ...

    def complete(
        self,
        cid: UUID,
        *,
        status: str,
        settling_stage: object,
        errors: Sequence[str] = (),
    ) -> None: ...


__all__ = ["ProtocolMemberJobStore"]
