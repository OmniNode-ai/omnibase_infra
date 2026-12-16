# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Print the open active-work items after a compaction boundary (OMN-21090).

WHY. Operator ruling 2026-12-13T14:42:20Z: work goes off the rails when the session is left
alone, because a compaction drops goals, decisions and requirements. The open ones are
re-shown from the ledger, never from a repository file.

WHAT. The transcript JSONL is replayed; a ``system`` record with subtype ``compact_boundary``
is a compaction. With none, nothing is read. With one, the open CLAIMs come from the ledger
reader node (the open-claims read of OMN-20547) and each is printed with its ticket and next
step (the CLAIM's ``scope=`` cell).

REFUSES. A reader that cannot answer raises :class:`LedgerReadRefusedError`; an unread
ledger is never printed as "no open work". Check-only: nothing is written.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.handlers.ledger_bus_calls import LedgerReadRefusedError
from omnibase_infra.handlers.ledger_open_claims_read import read_open_claims
from omnibase_infra.models.model_active_work_item import ModelActiveWorkItem
from omnibase_infra.models.model_compaction_active_work_request import (
    ModelCompactionActiveWorkRequest,
)
from omnibase_infra.models.model_compaction_active_work_result import (
    ModelCompactionActiveWorkResult,
)
from omnibase_infra.models.model_ledger_open_claim import ModelLedgerOpenClaim
from omnibase_infra.models.model_ledger_open_claims_request import (
    ModelLedgerOpenClaimsRequest,
)

_TICKET = re.compile(r"(?:^|\| )ticket=(OMN-\d+)")


def has_compaction_boundary(transcript: Path) -> bool:
    """True when a record of the transcript is a compact_boundary system record."""
    with transcript.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if (
                isinstance(record, dict)
                and record.get("type") == "system"
                and record.get("subtype") == "compact_boundary"
            ):
                return True
    return False


def _item(claim: ModelLedgerOpenClaim) -> ModelActiveWorkItem:
    cells = [c.strip() for c in claim.row.split("|")]
    ticket = _TICKET.search(claim.row)
    scope = next((c[len("scope=") :] for c in cells if c.startswith("scope=")), "")
    return ModelActiveWorkItem(
        stamp=claim.stamp,
        lane=claim.lane,
        ticket=ticket[1] if ticket else "",
        next_step=scope,
    )


def render(items: tuple[ModelActiveWorkItem, ...]) -> str:
    """The text printed into the resumed session."""
    lines = [f"ACTIVE-WORK after compaction: {len(items)} open item(s) from the ledger"]
    lines += [
        f"  {i.ticket or '-'} lane={i.lane} since {i.stamp} next: {i.next_step or '-'}"
        for i in items
    ]
    return "\n".join(lines)


def print_active_work(
    request: ModelCompactionActiveWorkRequest,
) -> ModelCompactionActiveWorkResult:
    """Items open after a compaction in the transcript, or none when it holds none."""
    if not has_compaction_boundary(Path(request.transcript_path)):
        return ModelCompactionActiveWorkResult(compacted=False, items=(), report="")
    claims = read_open_claims(
        ModelLedgerOpenClaimsRequest(
            reader_command=request.reader_command,
            reader=request.reader,
            window_hours=request.window_hours,
        )
    ).claims
    items = tuple(_item(c) for c in claims)
    return ModelCompactionActiveWorkResult(
        compacted=True, items=items, report=render(items)
    )


class HandlerCompactionActiveWork:
    """Fail closed: a boundary with an unread ledger is a refusal."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    def handle(
        self, request: ModelCompactionActiveWorkRequest
    ) -> ModelCompactionActiveWorkResult:
        """Items open after a compaction in the transcript, or none when it holds none."""
        return print_active_work(request)


__all__ = [
    "HandlerCompactionActiveWork",
    "LedgerReadRefusedError",
    "has_compaction_boundary",
]
