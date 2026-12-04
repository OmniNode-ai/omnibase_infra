# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One declared dev-lane branch install (OMN-17427)."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import TypeVar

from pydantic import (
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
)

from omnibase_infra.models.model_dev_lane_branch_install_entry_point import (
    ModelDevLaneBranchInstallEntryPoint,
)
from omnibase_infra.models.model_dev_lane_branch_install_file import (
    ModelDevLaneBranchInstallFile,
)
from omnibase_infra.models.model_dev_lane_install_base import (
    COMMIT_PATTERN,
    ModelDevLaneInstallBase,
)

__all__ = ["COMMIT_PATTERN", "ModelDevLaneBranchInstall"]

_PathT = TypeVar(
    "_PathT", ModelDevLaneBranchInstallFile, ModelDevLaneBranchInstallEntryPoint
)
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
    entry_points: tuple[ModelDevLaneBranchInstallEntryPoint, ...] = ()
    restart: bool = True

    @model_serializer(mode="wrap")
    def _omit_empty_entry_points(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        """Leave ``entry_points`` out when empty.

        The dev agent's model has no such field and forbids extras, so a record
        written with ``"entry_points": []`` makes it refuse the whole records file.
        """
        data: dict[str, object] = handler(self)
        if not data.get("entry_points"):
            data.pop("entry_points", None)
        return data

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

    @field_validator("files", "entry_points")
    @classmethod
    def _paths_distinct(
        cls, value: tuple[_PathT, ...], info: ValidationInfo
    ) -> tuple[_PathT, ...]:
        if len({v.path for v in value}) != len(value):
            raise ValueError(f"{info.field_name} must name distinct paths")
        return value
