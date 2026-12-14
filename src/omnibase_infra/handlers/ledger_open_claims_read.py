# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The open-claims read shared by the handlers that need the ledger's open CLAIMs (OMN-20547, OMN-21090).

Not a handler: ``HandlerLedgerOpenClaims`` and ``HandlerCompactionActiveWork`` both read through here, so
neither imports the other. A reader that cannot answer raises ``LedgerReadRefusedError``.
"""

from __future__ import annotations

import re

from omnibase_infra.handlers.ledger_bus_calls import call_reader
from omnibase_infra.models.model_ledger_open_claim import ModelLedgerOpenClaim
from omnibase_infra.models.model_ledger_open_claims_request import (
    ModelLedgerOpenClaimsRequest,
)
from omnibase_infra.models.model_ledger_open_claims_result import (
    ModelLedgerOpenClaimsResult,
)

_CLAIM_ROW = re.compile(r"^(?P<stamp>\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) \| CLAIM \|")
_OPEN_CLAIM = re.compile(r"^OPEN-CLAIM lane=(?P<lane>\S+) claim=(?P<stamp>\S+) ")
_LANE = re.compile(r"(?<![\w-])lane=([^\s|]+)")


def _call_reader(
    request: ModelLedgerOpenClaimsRequest, query: str, extra: tuple[str, ...]
) -> list[str]:
    return call_reader(
        request.reader_command, request.reader, query, request.window_hours, extra
    )


def read_open_claims(
    request: ModelLedgerOpenClaimsRequest,
) -> ModelLedgerOpenClaimsResult:
    """Every claim open in the window, each with its CLAIM row, oldest first."""
    opened = _call_reader(request, "open-claims", ())
    rows = _call_reader(request, "rows", ("--kind", "CLAIM"))
    texts: dict[tuple[str, str], str] = {}
    for line in rows:
        stamp = _CLAIM_ROW.match(line)
        lane = _LANE.search(line)
        if stamp and lane:
            texts[(stamp["stamp"], lane[1])] = line
    claims: list[ModelLedgerOpenClaim] = []
    for line in opened:
        hit = _OPEN_CLAIM.match(line)
        if hit is None:
            continue
        key = (hit["stamp"], hit["lane"])
        claims.append(
            ModelLedgerOpenClaim(stamp=key[0], lane=key[1], row=texts.get(key, line))
        )
    return ModelLedgerOpenClaimsResult(
        claims=tuple(sorted(claims, key=lambda c: c.stamp))
    )
