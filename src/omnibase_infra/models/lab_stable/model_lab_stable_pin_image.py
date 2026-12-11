# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One lab image's pin: the released build it runs and the build it rolls back to.

Ticket: OMN-27238
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.lab_stable.model_lab_stable_released_build import (
    ModelLabStableReleasedBuild,
)


class ModelLabStablePinImage(BaseModel):
    """The pin of one image: ``current`` and the ``rollback_target`` it restores.

    The rollback target is itself a released build with a passing receipt, so a
    broken running build is never recorded as the target.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    name: str = Field(min_length=1)
    current: ModelLabStableReleasedBuild
    rollback_target: ModelLabStableReleasedBuild
