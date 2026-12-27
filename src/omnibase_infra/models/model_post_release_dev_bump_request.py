# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Inputs for writing the evidence of the version bump that follows a release."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelPostReleaseDevBumpRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operation: Literal["post_release_dev_bump.write_evidence"] = (
        "post_release_dev_bump.write_evidence"
    )
    released_version: str = Field(pattern=r"^v?\d+\.\d+\.\d+$")
    repo_root: str = "."
