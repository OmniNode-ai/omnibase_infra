# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The lane fields the dev boot guard reads to find a lane's runtime containers."""

from collections.abc import Sequence
from typing import Protocol


class ProtocolLaneRuntimeContainers(Protocol):
    """The lane fields ``read_last_ran_images`` reads."""

    @property
    def runtime_health_targets(self) -> Sequence[tuple[str, int]]: ...

    @property
    def disabled_services(self) -> frozenset[str]: ...
