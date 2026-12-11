# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One released image build named by digest, with the receipt that justified it.

Ticket: OMN-27238
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

#: An image digest, never a tag: ``sha256:`` and 64 lowercase hex characters.
DIGEST_PATTERN = r"^sha256:[0-9a-f]{64}$"

#: The receipt value of a build no passing lab-pass receipt covers. Only an
#: unverified pin may carry it.
UNRECEIPTED = "unreceipted"


class ModelLabStableReleasedBuild(BaseModel):
    """A released build of one lab image.

    ``digest`` is the content digest of the image. ``release`` names the
    omnibase_infra tag and ``receipt`` the passing lab-pass receipt bound to
    that digest; both are required, so a build with no release or no passing
    receipt cannot be written down as a pin or a rollback target.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    digest: str = Field(pattern=DIGEST_PATTERN)
    release: str = Field(min_length=1)
    receipt: str = Field(min_length=1)
