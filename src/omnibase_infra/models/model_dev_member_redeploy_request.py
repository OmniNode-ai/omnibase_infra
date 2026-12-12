# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One dev runtime member redeploy request (OMN-27397)."""

from pydantic import BaseModel, ConfigDict


class ModelDevMemberRedeployRequest(BaseModel):
    """The member host key, the lane the command targets and the dev build ref."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    member: str
    runtime_lane: str
    git_ref: str
