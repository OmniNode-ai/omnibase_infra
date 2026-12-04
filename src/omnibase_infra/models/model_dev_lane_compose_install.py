# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One declared dev-lane service install: a compose service named by a pinned file (OMN-19998)."""

from __future__ import annotations

import re
from datetime import UTC, datetime

from pydantic import ConfigDict, field_validator

from omnibase_infra.models.model_dev_lane_branch_install_file import SHA256_PATTERN
from omnibase_infra.models.model_dev_lane_install_base import ModelDevLaneInstallBase

_SERVICE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_RELATIVE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./-]{0,199}$")


class ModelDevLaneComposeInstall(ModelDevLaneInstallBase):
    """A compose service the dev lane runs before its change merges.

    The record names the branch's compose file by sha256 (its bytes are kept beside
    the record) and the one service in it that the deploy agent starts with
    ``docker compose up`` after every recreate, until the record expires or the
    change merges.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    service: str
    compose_path: str
    compose_sha256: str

    @field_validator("registered_by", "service")
    @classmethod
    def _token_shape(cls, value: str) -> str:
        if not _SERVICE.match(value):
            raise ValueError("registered_by and service must be name tokens")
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
