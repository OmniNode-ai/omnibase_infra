# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The slice of the deploy agent the lab build-step push calls (OMN-27641)."""

from __future__ import annotations

from typing import Protocol

from omnibase_infra.protocols.protocol_build_push_command import (
    ProtocolBuildPushCommand,
)
from omnibase_infra.protocols.protocol_lab_shadow_roll_applier import (
    ProtocolLabShadowRollApplier,
)


class ProtocolBuildPushAgent(Protocol):
    """The slice of the deploy agent the build-step push calls."""

    _current_git_sha: str

    def _resolve_lab_overlay_sha(
        self, cmd: ProtocolBuildPushCommand, *, action: str, sha: str
    ) -> str | None: ...

    def _lab_overlay_applier(self) -> ProtocolLabShadowRollApplier: ...
