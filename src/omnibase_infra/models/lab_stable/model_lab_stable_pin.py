# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The lab stable pin record (``config/lab/lab-stable-pin.yaml``).

Ticket: OMN-27238
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from omnibase_infra.models.lab_stable.model_lab_stable_pin_image import (
    ModelLabStablePinImage,
)


class ModelLabStablePin(BaseModel):
    """Every lab stable image, pinned by digest to a released build.

    ``bootstrap`` is ``in-progress`` while a governed bootstrap restore is
    recreating the lane, persisted before the recreate so an interrupted
    restore recovers from this record, and ``complete`` once the set is
    published.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    schema_version: str = Field(min_length=1)
    promoted_at: str = Field(min_length=1)
    bootstrap: Literal["in-progress", "complete"]
    images: tuple[ModelLabStablePinImage, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _image_names_are_unique(self) -> ModelLabStablePin:
        names = [image.name for image in self.images]
        duplicated = sorted({name for name in names if names.count(name) > 1})
        if duplicated:
            raise ValueError(f"duplicate pinned image names: {', '.join(duplicated)}")
        return self
