# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What a lab host volume is made of (OMN-28173)."""

from enum import StrEnum


class EnumHostVolumeKind(StrEnum):
    NVME = "nvme"
    SSD = "ssd"
    ROTATIONAL = "rotational"
    RAM = "ram"


__all__ = ["EnumHostVolumeKind"]
