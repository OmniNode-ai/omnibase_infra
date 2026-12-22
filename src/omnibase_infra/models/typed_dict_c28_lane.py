# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""C28 bus lane wire evidence and collector results (OMN-28024).

The shapes the bus lane access collects and grades. They mirror the board probe's consumer-flow
shapes for the sections the bus lane takes (kinds, cursor, boot); a test holds the two sets of
fields equal so the lane and the probe grade the same evidence.

Values which the grader checks for integer-ness stay JSON values: parsing must not turn a
boolean, float or numeric string into a passing integer counter.
"""

from __future__ import annotations

from pydantic import ConfigDict, JsonValue, with_config
from typing_extensions import TypedDict


@with_config(ConfigDict(extra="allow"))
class TypedDictC28LaneRow(TypedDict, total=False):
    """One exposure row, retaining raw counters and unknown metadata."""

    consumer_group: JsonValue
    topic: JsonValue
    window_start: JsonValue
    messages_in: JsonValue
    messages_out: JsonValue
    flow_state: JsonValue


@with_config(ConfigDict(extra="allow"))
class TypedDictC28LanePage(TypedDict, total=False):
    """Cursor metadata copied without coercion from the exposure API."""

    row_count: JsonValue
    row_limit: JsonValue
    next_cursor: JsonValue
    backing: JsonValue
    data_freshness: JsonValue
    end_proof: JsonValue


class TypedDictC28LaneResponse(TypedDictC28LanePage):
    """An exposure response has a rows list in addition to page metadata."""

    rows: list[TypedDictC28LaneRow]


class TypedDictC28LaneWalk(TypedDict):
    """Collector's complete bounded cursor walk."""

    pages: list[TypedDictC28LanePage]
    rows: list[TypedDictC28LaneRow]
    terminated: bool
    second_page_differs: bool | None


@with_config(ConfigDict(extra="allow"))
class TypedDictC28LaneKinds(TypedDict, total=False):
    """Full samples and the convenience view filtered by kind."""

    samples: list[list[TypedDictC28LaneRow]]
    view: list[dict[str, list[TypedDictC28LaneRow]]]


@with_config(ConfigDict(extra="allow"))
class TypedDictC28LaneCursor(TypedDict, total=False):
    """Cursor evidence compared with the live database window."""

    pages: list[TypedDictC28LanePage]
    terminated: JsonValue
    second_page_differs: JsonValue
    rows: int
    walked_groups: list[str]
    walked_pairs: int
    live_groups: list[str]
    undeclared_cursor_control: dict[str, bool] | None


@with_config(ConfigDict(extra="allow"))
class TypedDictC28LaneInjection(TypedDict, total=False):
    """Publication evidence and observed malformed-trigger effects."""

    marker: str
    correlation_id: str
    published_at: str
    offset: JsonValue
    envelope_copied_from_offset: JsonValue
    dlq_copies: JsonValue
    seam_dlq_before: int
    seam_dlq_after: int
    publish_error: str


@with_config(ConfigDict(extra="allow"))
class TypedDictC28LaneBoot(TypedDict, total=False):
    """Boot-scoped traffic and injected-error facts."""

    applied_hwm_before: JsonValue
    applied_hwm_after: JsonValue
    applied_window_seconds: JsonValue
    injection: TypedDictC28LaneInjection
    seam_dlq_hwm: list[int]
    natural_dead_letters: JsonValue
    natural_dead_letters_first: list[str]


class TypedDictC28LaneCollected(TypedDict, total=False):
    """Sections assembled before the observation model is constructed."""

    kinds: TypedDictC28LaneKinds
    cursor: TypedDictC28LaneCursor
    boot: TypedDictC28LaneBoot
