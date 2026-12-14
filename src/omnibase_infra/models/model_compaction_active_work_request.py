# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to print the open active-work items after a compaction boundary (OMN-21090)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelCompactionActiveWorkRequest(BaseModel):
    """The transcript to replay, the reader command and the window; none has a default."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    transcript_path: str = Field(min_length=1)
    reader_command: str = Field(min_length=1)
    reader: str = Field(min_length=1)
    window_hours: int = Field(gt=0)
