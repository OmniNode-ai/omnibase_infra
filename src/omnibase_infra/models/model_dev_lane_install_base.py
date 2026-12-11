# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The fields every declared dev-lane install shares (OMN-19998)."""

from __future__ import annotations

import re
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{2,79}$")
_REPO = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_TICKET = re.compile(r"^OMN-\d+$")


class ModelDevLaneInstallBase(BaseModel):
    """Identity, source and label of one declared dev-lane install.

    A file install and a compose install both extend this, so code that only
    needs the shared fields takes this type rather than a union.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    repo: str
    pr: int | None = Field(default=None, gt=0)
    branch: str = Field(min_length=1, max_length=200)
    head: str
    ticket: str
    registered_by: str
    registered_at: datetime
    expires_at: datetime

    @property
    def pr_text(self) -> str:
        return f"#{self.pr}" if self.pr is not None else "none"

    @property
    def label(self) -> str:
        """``repo#pr``, or ``repo@sha12`` when no pull request is open."""
        if self.pr is not None:
            return f"{self.repo}#{self.pr}"
        return f"{self.repo}@{self.head[:12]}"

    @field_validator("id")
    @classmethod
    def _id_shape(cls, value: str) -> str:
        if not _ID.match(value):
            raise ValueError("id must be a lowercase token of 3 to 80 characters")
        return value

    @field_validator("repo")
    @classmethod
    def _repo_shape(cls, value: str) -> str:
        if not _REPO.match(value):
            raise ValueError("repo must be a repository name such as omnibase_infra")
        return value

    @field_validator("head")
    @classmethod
    def _head_sha(cls, value: str) -> str:
        if not COMMIT_PATTERN.match(value):
            raise ValueError("head must be a full 40 character commit sha")
        return value

    @field_validator("ticket")
    @classmethod
    def _ticket_shape(cls, value: str) -> str:
        if not _TICKET.match(value):
            raise ValueError("ticket must look like OMN-123")
        return value

    @field_validator("registered_at", "expires_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("timestamps must carry a timezone")
        return value.astimezone(UTC)
