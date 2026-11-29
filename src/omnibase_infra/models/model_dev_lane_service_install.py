# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One declared dev-lane service install: a compose service named by a pinned file (OMN-19998)."""

from __future__ import annotations

import re
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from omnibase_infra.models.model_dev_lane_branch_install import COMMIT_PATTERN
from omnibase_infra.models.model_dev_lane_branch_install_file import SHA256_PATTERN

_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{2,79}$")
_REPO = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_TICKET = re.compile(r"^OMN-\d+$")
_SERVICE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_RELATIVE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./-]{0,199}$")


class ModelDevLaneServiceInstall(BaseModel):
    """A compose service the dev lane runs before its change merges.

    The record names the branch's compose file by sha256 (its bytes are kept beside
    the record) and the one service in it that the deploy agent starts with
    ``docker compose up`` after every recreate, until the record expires or the
    change merges.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    repo: str
    pr: int | None = Field(default=None, gt=0)
    branch: str = Field(min_length=1, max_length=200)
    head: str
    ticket: str
    registered_by: str
    service: str
    compose_path: str
    compose_sha256: str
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

    @field_validator("ticket")
    @classmethod
    def _ticket_shape(cls, value: str) -> str:
        if not _TICKET.match(value):
            raise ValueError("ticket must look like OMN-123")
        return value

    @field_validator("registered_by")
    @classmethod
    def _lane_shape(cls, value: str) -> str:
        if not _SERVICE.match(value):
            raise ValueError("registered_by must be a lane token")
        return value

    @field_validator("head")
    @classmethod
    def _head_sha(cls, value: str) -> str:
        if not COMMIT_PATTERN.match(value):
            raise ValueError("head must be a full 40 character commit sha")
        return value

    @field_validator("service")
    @classmethod
    def _service_shape(cls, value: str) -> str:
        if not _SERVICE.match(value):
            raise ValueError("service must be a compose service name")
        return value

    @field_validator("compose_path")
    @classmethod
    def _path_shape(cls, value: str) -> str:
        if not _RELATIVE.match(value) or ".." in value.split("/"):
            raise ValueError(
                "compose_path must be a relative path inside the repository"
            )
        return value

    @field_validator("compose_sha256")
    @classmethod
    def _sha_shape(cls, value: str) -> str:
        if not SHA256_PATTERN.match(value):
            raise ValueError("compose_sha256 must be 64 lowercase hex characters")
        return value

    @field_validator("registered_at", "expires_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("timestamps must carry a timezone")
        return value.astimezone(UTC)
