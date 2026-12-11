# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The command fields the dev boot guard reads to restore pinned images."""

from collections.abc import Mapping
from typing import Protocol


class ProtocolPinnedRestoreCommand(Protocol):
    """The command fields ``restore_pinned_images`` reads."""

    @property
    def pinned_images(self) -> Mapping[str, str]: ...

    @property
    def runtime_lane(self) -> object: ...
