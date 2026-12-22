# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What may be written to a lab host volume (OMN-28173)."""

from enum import StrEnum


class EnumHostVolumeWriter(StrEnum):
    RUNNER_WORK = "runner_work"
    RUNNER_CACHE = "runner_cache"
    LANE_WORKSPACE = "lane_workspace"
    IMAGE_STORE = "image_store"
    SWAP = "swap"


__all__ = ["EnumHostVolumeWriter"]
