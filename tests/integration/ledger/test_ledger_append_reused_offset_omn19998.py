# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A reused broker offset carrying a different record is kept (OMN-19998).

A broker that loses its log issues offsets from zero again while the ledger
keeps its rows. With the position alone as the idempotency key, every such
record was discarded as a duplicate and no error was raised.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import pytest

if TYPE_CHECKING:
    from omnibase_infra.nodes.node_ledger_write_effect.handlers.handler_ledger_append import (
        HandlerLedgerAppend,
    )

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


@pytest.mark.asyncio
async def test_new_record_at_reused_offset_is_written(
    ledger_append_handler: HandlerLedgerAppend,
    make_ledger_payload: Callable[..., Any],
    cleanup_event_ledger: list[UUID | None],
) -> None:
    offset = int(uuid4().int % (2**62))
    before_reset = make_ledger_payload(
        kafka_offset=offset,
        event_value=base64.b64encode(b'{"run": "before"}').decode("ascii"),
    )
    after_reset = make_ledger_payload(
        kafka_offset=offset,
        event_value=base64.b64encode(b'{"run": "after"}').decode("ascii"),
    )

    first = await ledger_append_handler.append(before_reset)
    second = await ledger_append_handler.append(after_reset)
    redelivered = await ledger_append_handler.append(after_reset)
    cleanup_event_ledger.extend([first.ledger_entry_id, second.ledger_entry_id])

    assert first.duplicate is False
    assert second.duplicate is False
    assert second.ledger_entry_id is not None
    assert second.ledger_entry_id != first.ledger_entry_id
    assert redelivered.duplicate is True
