# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Observed result of a host unit retire."""

from pydantic import BaseModel, ConfigDict


class ModelHostUnitRetireResult(BaseModel):
    """``planned`` is the selection, ``removed`` what the host read back gone, ``manifest_dropped`` what left the manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    success: bool
    host_name: str = ""
    planned: tuple[str, ...] = ()
    present: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    manifest_dropped: tuple[str, ...] = ()
    error_message: str | None = None
