# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The kinds and cursor clause graders of the C28 bus lane access (OMN-28024).

These are the pure graders of ``handler_consumer_flow``, held here because a handler
module may not import another handler module. They grade the same wire rows by the
same expectations; the tests of both hold the two to the same cases.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeGuard

from omnibase_infra.nodes.node_board_probe_effect.handlers._consumer_flow_constants import (
    KINDS,
    LIVE_WINDOW_MINUTES,
)
from omnibase_infra.nodes.node_board_probe_effect.models.model_consumer_flow_check import (
    ModelConsumerFlowCheck,
)
from omnibase_infra.nodes.node_board_probe_effect.models.typed_dict_consumer_flow import (
    TypedDictConsumerFlowCursor,
    TypedDictConsumerFlowPage,
    TypedDictConsumerFlowRow,
)


def add_check(
    rec: list[ModelConsumerFlowCheck], clause: str, name: str, ok: bool, evidence: str
) -> None:
    rec.append(
        ModelConsumerFlowCheck(clause=clause, name=name, ok=bool(ok), evidence=evidence)
    )


def is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def kind_rows(
    rows: Sequence[TypedDictConsumerFlowRow], prefix: str, topic: str
) -> list[TypedDictConsumerFlowRow]:
    return [
        r
        for r in rows
        if isinstance(r, dict)
        and str(r.get("consumer_group", "")).partition(".")[2].startswith(prefix)
        and r.get("topic") == topic
    ]


def grade_kinds(
    rec: list[ModelConsumerFlowCheck],
    samples: Sequence[Sequence[TypedDictConsumerFlowRow]],
) -> None:
    """CLAUSE 1 over ``samples``: each is every row one full walk returned."""
    add_check(
        rec,
        "kinds",
        "sampled_more_than_once",
        len(samples) >= 2,
        f"{len(samples)} sample(s); one sample cannot show a window advancing",
    )
    for kind, prefix, topic, counter in KINDS:
        per_sample = [kind_rows(s, prefix, topic) for s in samples]
        present = [bool(rows) for rows in per_sample]
        add_check(
            rec,
            "kinds",
            f"{kind}_present_in_every_sample",
            bool(per_sample) and all(present),
            f"<env>.{prefix}* on {topic}: present per sample {present}",
        )
        flat = [r for rows in per_sample for r in rows]
        bad = [
            (
                r.get("consumer_group"),
                r.get("flow_state"),
                r.get("messages_in"),
                r.get("messages_out"),
            )
            for r in flat
            if not (
                is_int(r.get("messages_in"))
                and is_int(r.get("messages_out"))
                and r.get("flow_state") not in (None, "UNKNOWN")
            )
        ]
        add_check(
            rec,
            "kinds",
            f"{kind}_instrumented",
            bool(flat) and not bad,
            "every row has integer in/out counters and a state other than UNKNOWN"
            if flat and not bad
            else f"uninstrumented rows (group, state, in, out): {bad[:5]} of {len(flat)}",
        )
        starts = sorted(
            {str(r.get("window_start")) for r in flat if r.get("window_start")}
        )
        add_check(
            rec,
            "kinds",
            f"{kind}_window_advances",
            len(starts) >= 2,
            f"{len(starts)} distinct window_start value(s) across the samples: {starts[:6]}",
        )
        moved = [value for r in flat if is_int(value := r.get(counter))]
        add_check(
            rec,
            "kinds",
            f"{kind}_{counter}_counted",
            any(v > 0 for v in moved),
            f"{counter} per row across the samples: {moved[:12]}",
        )


def grade_cursor(
    rec: list[ModelConsumerFlowCheck], cur: TypedDictConsumerFlowCursor
) -> None:
    """CLAUSE 3 over one full walk and the live window read before it."""
    pages: list[TypedDictConsumerFlowPage] = cur.get("pages") or []
    add_check(
        rec,
        "cursor",
        "walk_terminates",
        bool(pages) and bool(cur.get("terminated")),
        f"{len(pages)} page(s); last next_cursor "
        f"{pages[-1].get('next_cursor') if pages else None!r}; terminated={cur.get('terminated')}",
    )
    # OMN-19812: the fixed 2000-row served window (omnimarket#3119, OMN-20152)
    # makes an exactly-full final page normal, so the end is measured, not assumed.
    silent_truncation = [
        i
        for i, p in enumerate(pages)
        if is_int(count := p.get("row_count"))
        and is_int(limit := p.get("row_limit"))
        and count >= limit
        and not p.get("next_cursor")
        and not (
            isinstance(end_proof := p.get("end_proof"), dict)
            and end_proof.get("proven") is True
        )
    ]
    proof = pages[-1].get("end_proof") if pages else None
    add_check(
        rec,
        "cursor",
        "truncated_pages_carry_a_cursor",
        bool(pages) and not silent_truncation,
        f"pages at row_limit with a null next_cursor: {silent_truncation}"
        f"; full final page proven the end by a since= read past it: {proof}",
    )
    advancing = cur.get("second_page_differs")
    add_check(
        rec,
        "cursor",
        "since_advances",
        bool(pages) and (len(pages) < 2 or advancing is True),
        "single page, nothing to advance past"
        if len(pages) < 2
        else f"page 2 via since= differs from page 1: {advancing}",
    )
    live = set(cur.get("live_groups") or [])
    walked = set(cur.get("walked_groups") or [])
    add_check(
        rec,
        "cursor",
        "live_window_is_non_empty",
        bool(live),
        f"{len(live)} distinct consumer groups in the last {LIVE_WINDOW_MINUTES} minutes "
        "(an empty window would make the comparison vacuous)",
    )
    unreachable = sorted(live - walked)
    add_check(
        rec,
        "cursor",
        "every_live_group_reachable",
        bool(live) and not unreachable,
        f"live {len(live)}, walked {len(walked)}, unreachable {len(unreachable)}: {unreachable[:10]}",
    )
