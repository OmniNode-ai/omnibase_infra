# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One declared dev-lane branch install (OMN-17427)."""

from __future__ import annotations

import re
from datetime import UTC, datetime

from pydantic import ConfigDict, Field, field_validator

from omnibase_infra.models.model_dev_lane_branch_install_file import (
    ModelDevLaneBranchInstallFile,
)
from omnibase_infra.models.model_dev_lane_install_base import (
    COMMIT_PATTERN,
    ModelDevLaneInstallBase,
)

__all__ = ["COMMIT_PATTERN", "ModelDevLaneBranchInstall"]

_SERVICE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_LANE_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


class ModelDevLaneBranchInstall(ModelDevLaneInstallBase):
    """A fix installed from its branch into running dev-lane containers.

    The record is declared before the merge, so it names where the fix comes
    from (repository, branch and full head sha, and the PR number when one is
    open; OMN-26764: a fix is installed first and the change opened after), where it lands (services and the
    container path and sha256 of each file) and when it stops being re-applied
    (an expiry, or the merge).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    services: tuple[str, ...] = Field(min_length=1)
    files: tuple[ModelDevLaneBranchInstallFile, ...] = Field(min_length=1)
    restart: bool = True

    @field_validator("registered_by")
    @classmethod
    def _lane_shape(cls, value: str) -> str:
        if not _LANE_TOKEN.match(value):
            raise ValueError("registered_by must be a lane token")
        return value

    @field_validator("services")
    @classmethod
    def _services_shape(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value) or not all(_SERVICE.match(s) for s in value):
            raise ValueError("services must be distinct compose service names")
        return value

    @field_validator("files")
    @classmethod
    def _files_distinct(
        cls, value: tuple[ModelDevLaneBranchInstallFile, ...]
    ) -> tuple[ModelDevLaneBranchInstallFile, ...]:
        if len({f.path for f in value}) != len(value):
            raise ValueError("files must name distinct container paths")
        return value
