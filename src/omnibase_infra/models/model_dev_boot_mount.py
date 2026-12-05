# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One mount of a container as Docker inspect reports it."""

from typing import NotRequired

from typing_extensions import TypedDict


class ModelDevBootMount(TypedDict):
    Destination: str
    RW: NotRequired[bool]
