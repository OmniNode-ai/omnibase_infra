# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The key a dev member command names its member by (OMN-28269)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelMemberKey(BaseModel):
    """``<kind>:<host>`` or ``<host>``; the kind is empty when the key names none."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    host: str

    @classmethod
    def parse(cls, member: str) -> ModelMemberKey:
        """The one reader of the key: the fence that runs before the load gate and the
        redeploy node that runs after it both ask here."""
        kind, _, host = member.rpartition(":")
        return cls(kind=kind, host=host)
