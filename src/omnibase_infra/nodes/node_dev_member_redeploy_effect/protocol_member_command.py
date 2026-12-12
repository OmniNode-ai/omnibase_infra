# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The rebuild command fields the member redeploy reads (OMN-27397)."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID


class ProtocolMemberCommand(Protocol):
    """The fields of a rebuild command the member redeploy reads."""

    @property
    def correlation_id(self) -> UUID: ...

    @property
    def member(self) -> str: ...

    @property
    def git_ref(self) -> str: ...

    @property
    def runtime_lane(self) -> object: ...

    @property
    def build_source(self) -> object: ...


__all__ = ["ProtocolMemberCommand"]
