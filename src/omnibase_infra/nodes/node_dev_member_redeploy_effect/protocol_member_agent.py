# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy agent as a member job uses it (OMN-27397)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol
from uuid import UUID

from omnibase_infra.nodes.node_dev_member_redeploy_effect.protocol_member_executor import (
    ProtocolMemberExecutor,
)
from omnibase_infra.nodes.node_dev_member_redeploy_effect.protocol_member_job_store import (
    ProtocolMemberJobStore,
)


class ProtocolMemberAgent(Protocol):
    """The deploy agent state and calls a member job makes."""

    job_store: ProtocolMemberJobStore
    executor: ProtocolMemberExecutor
    _state: str
    _current_git_sha: str

    def _publish_terminal(
        self, cid: UUID, *, facts: object, onex_api_delivery: object
    ) -> None: ...

    def _terminal_facts(
        self, failed: Sequence[str], services: Sequence[str], delivery: object
    ) -> object: ...


__all__ = ["ProtocolMemberAgent"]
