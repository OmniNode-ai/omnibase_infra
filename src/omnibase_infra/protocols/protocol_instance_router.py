# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One deploy agent's routing: its loaded table and the instance it runs as (OMN-26485)."""

from __future__ import annotations

from typing import Protocol

from omnibase_infra.protocols.protocol_agent_instance import ProtocolAgentInstance
from omnibase_infra.protocols.protocol_routing_table import ProtocolRoutingTable


class ProtocolInstanceRouter(Protocol):
    table: ProtocolRoutingTable
    instance: ProtocolAgentInstance
