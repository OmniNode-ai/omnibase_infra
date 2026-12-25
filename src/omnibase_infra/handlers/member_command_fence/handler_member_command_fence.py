# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Whether a dev member command belongs to another host (OMN-27442).

A member command names the host whose member runs the redeploy, and only the agent on that
host can run it. The agent used to learn that after the load gate had admitted the command, and
the gate's recreate window is spent by the first command it admits, so on 2026-12-14 one such
command (taken at 01:00Z and refused ``foreign_member``) cost every command behind it an hour,
at 02:00Z and 03:00Z again.

Pure: ``handle(request) -> decision``, no clock, no I/O. The key is split by
``ModelMemberKey.parse``, which the member redeploy node uses too.
"""

from __future__ import annotations

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_member_command_fence_decision import (
    ModelMemberCommandFenceDecision,
)
from omnibase_infra.models.model_member_command_fence_request import (
    ModelMemberCommandFenceRequest,
)
from omnibase_infra.models.model_member_key import ModelMemberKey


class HandlerMemberCommandFence:
    """Classify a member command as foreign to this host (contract-bound, pure)."""

    @property
    def handler_type(self) -> EnumHandlerType:
        """Return the pure compute role."""
        return EnumHandlerType.COMPUTE_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """Return the deterministic compute category."""
        return EnumHandlerTypeCategory.COMPUTE

    def handle(
        self, request: ModelMemberCommandFenceRequest
    ) -> ModelMemberCommandFenceDecision:
        if not request.member:
            return ModelMemberCommandFenceDecision(foreign=False)
        host = ModelMemberKey.parse(request.member).host
        if host == request.agent_host:
            return ModelMemberCommandFenceDecision(foreign=False, host=host)
        return ModelMemberCommandFenceDecision(
            foreign=True,
            host=host,
            reason=(
                f"member {host!r} runs on its own host, not {request.agent_host!r}; "
                "refused before the load gate so it never spends the recreate window"
            ),
        )
