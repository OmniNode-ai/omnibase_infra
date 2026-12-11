# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The listing predicate for registry rows that source MCP tools (OMN-26842, T5).

A row is listable only when it is ACTIVE, not withdrawn, ``mcp_enabled``, stamped
with its announcer's committed generation, and a member of that generation's
sealed roster. The checks are in that order and the first failing clause names
the reason. The formal model is ``formal/registry_generation_commit``.

Legacy rule (T8's compatibility before T5): a row with no generation stamp is
committed only while its announcer has no committed generation, so it is
listable then (ACTIVE and mcp_enabled) and hidden after the announcer's first
commit. A stamped row of an announcer with nothing committed is staged, not listed.
"""

from __future__ import annotations

from omnibase_infra.enums import (
    EnumHandlerType,
    EnumHandlerTypeCategory,
    EnumRegistrationState,
)
from omnibase_infra.enums.enum_registry_listing_reason import EnumRegistryListingReason
from omnibase_infra.models.registration.model_registry_mcp_listing_request import (
    ModelRegistryMcpListingRequest,
)
from omnibase_infra.models.registration.model_registry_mcp_listing_result import (
    ModelRegistryMcpListingResult,
)

_REASON = EnumRegistryListingReason


class HandlerRegistryMcpListing:
    """Decide whether one projected row is listed as an MCP tool source."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.COMPUTE

    def handle(
        self, request: ModelRegistryMcpListingRequest
    ) -> ModelRegistryMcpListingResult:
        return ModelRegistryMcpListingResult(
            listable=(reason := self._decide(request)).is_listable, reason=reason
        )

    @staticmethod
    def _decide(request: ModelRegistryMcpListingRequest) -> EnumRegistryListingReason:
        row = request.row
        if row.withdrawn:
            return _REASON.WITHDRAWN
        if row.state != EnumRegistrationState.ACTIVE:
            return _REASON.NOT_ACTIVE
        if not row.mcp_enabled:
            return _REASON.NOT_MCP_ENABLED
        committed = request.announcer.committed_generation if request.announcer else 0
        if committed == 0:
            return (
                _REASON.LEGACY_UNSTAMPED
                if row.generation is None
                else _REASON.PENDING_COMMIT
            )
        if row.generation is None:
            return _REASON.UNSTAMPED_AFTER_COMMIT
        if row.generation < committed:
            return _REASON.SUPERSEDED
        if row.generation > committed:
            return _REASON.PENDING_COMMIT
        assert request.announcer is not None
        if row.node_id not in request.announcer.sealed_roster:
            return _REASON.OUTSIDE_SEALED_ROSTER
        return _REASON.LISTABLE
