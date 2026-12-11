# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The outcome of one dev runtime member redeploy (OMN-27397)."""

from pydantic import BaseModel, ConfigDict


class ModelDevMemberRedeployResult(BaseModel):
    """The member and the image digest its container was read back running."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    member: str
    image_digest: str
