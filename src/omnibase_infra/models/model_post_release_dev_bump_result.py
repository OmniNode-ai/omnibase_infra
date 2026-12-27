# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The files the post-release bump's evidence was written to, or a refusal."""

from pydantic import BaseModel, ConfigDict


class ModelPostReleaseDevBumpResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    success: bool
    written_paths: tuple[str, ...] = ()
    error_message: str = ""
