# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A new record at a reused broker offset is stored (OMN-19998).

A broker that loses its log issues offsets from zero again while the ledger
keeps its rows. Such a record was discarded and reported as a duplicate, with
no error, so nobody saw the ledger stop.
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


def _value(text: bytes) -> str:
    return base64.b64encode(text).decode("ascii")


@pytest.mark.asyncio
async def test_a_new_record_at_a_held_position_is_stored_and_a_repeat_is_not(
    ledger_append_handler: HandlerLedgerAppend,
    make_ledger_payload: Callable[..., Any],
    cleanup_event_ledger: list[UUID | None],
) -> None:
    offset = int(uuid4().int % (2**62))
    before = make_ledger_payload(kafka_offset=offset, event_value=_value(b"before"))
    after = make_ledger_payload(kafka_offset=offset, event_value=_value(b"after"))

    results = [
        await ledger_append_handler.append(record)
        for record in (before, after, before, after)
    ]
    cleanup_event_ledger.extend(r.ledger_entry_id for r in results)

    assert [r.duplicate for r in results] == [False, False, True, True]
