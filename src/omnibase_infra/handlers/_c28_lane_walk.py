# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The bounded cursor walk of the C28 bus lane access (OMN-28024).

The same walk, end proof included, as the board probe's collector, which a test holds to the
same pages. It takes the exposure's page reader as a function so the lane's HTTP client is the
only thing it reads through.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import TypeGuard

from omnibase_infra.handlers._c28_lane_constants import CURSOR_FIELD
from omnibase_infra.models.typed_dict_c28_lane import (
    TypedDictC28LanePage,
    TypedDictC28LaneResponse,
    TypedDictC28LaneRow,
    TypedDictC28LaneWalk,
)


def is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def probe_correlation_id() -> str:
    """A correlation id the probe's own boundary line is recognised by."""
    return str(uuid.UUID(hex="c28c28c2c28c" + uuid.uuid4().hex[12:]))


def walk(
    page: Callable[[dict[str, str]], TypedDictC28LaneResponse], max_pages: int = 200
) -> TypedDictC28LaneWalk:
    pages: list[TypedDictC28LanePage] = []
    rows: list[TypedDictC28LaneRow] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()
    first_rows: list[TypedDictC28LaneRow] = []
    second_rows: list[TypedDictC28LaneRow] = []
    terminated = False
    while len(pages) < max_pages:
        body = page({"since": cursor} if cursor else {})
        page_rows = body["rows"]
        if not pages:
            first_rows = page_rows[:3]
        elif len(pages) == 1:
            second_rows = page_rows[:3]
        pages.append(
            {
                "row_count": body.get("row_count"),
                "row_limit": body.get("row_limit"),
                "next_cursor": body.get("next_cursor"),
                "backing": body.get("backing"),
                "data_freshness": body.get("data_freshness"),
            }
        )
        rows.extend(page_rows)
        nxt = body.get("next_cursor")
        if not nxt:
            terminated = True
            break
        if str(nxt) in seen_cursors:
            break
        seen_cursors.add(str(nxt))
        cursor = str(nxt)
    if (
        terminated
        and is_int(count := pages[-1].get("row_count"))
        and is_int(limit := pages[-1].get("row_limit"))
        and count >= limit
        and not pages[-1].get("next_cursor")
    ):
        last = max(
            (
                int(value)
                for row in page_rows
                if is_int(value := row.get(CURSOR_FIELD))
                or (isinstance(value, str) and value.isdigit())
            ),
            default=None,
        )
        pages[-1]["end_proof"] = {
            "since": None,
            "beyond_row_count": None,
            "reread_next_cursor": None,
            "proven": False,
        }
        if last is not None:
            beyond = page({"since": str(last)})
            beyond_n = len(beyond["rows"])
            reread_next_cursor = None
            if beyond_n:
                reread = page({"since": cursor} if cursor else {})
                reread_next_cursor = reread.get("next_cursor")
            pages[-1]["end_proof"] = {
                "since": str(last),
                "beyond_row_count": beyond_n,
                "reread_next_cursor": reread_next_cursor,
                "proven": beyond_n == 0 or bool(reread_next_cursor),
            }
    return {
        "pages": pages,
        "rows": rows,
        "terminated": terminated,
        "second_page_differs": (second_rows != first_rows) if len(pages) > 1 else None,
    }
